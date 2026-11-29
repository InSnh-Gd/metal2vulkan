mod shader;

use serde_json::json;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
enum Element {
    F16,
    BF16,
    I8,
    U8,
}

impl Element {
    fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I8 => "i8",
            Self::U8 => "u8",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Coordinate {
    Zero,
    GroupX,
    GroupY,
}

#[derive(Default)]
struct View<'a> {
    backing: Option<&'a str>,
    coordinates: [Option<Coordinate>; 2],
}

impl View<'_> {
    fn matches(&self, backing: &str, x: Coordinate, y: Coordinate) -> bool {
        self.backing == Some(backing) && self.coordinates == [Some(x), Some(y)]
    }
}

const DIRECT: &str = "__tensorops_impl_matmul2d_op_run_dv_";
const COOPERATIVE: &str = "__tensorops_impl_matmul2d_op_run_cooperative_dv_";
const COOP: &str = "__tensorops_impl_matmul2d_op_cooperative_tensor_";

fn last(text: &str) -> &str {
    text.split_ascii_whitespace().last().unwrap_or_default()
}

fn call(text: &str) -> Option<(&str, Vec<&str>)> {
    let (_, signature) = text.split_once('@')?;
    let (name, args) = signature.split_once('(')?;
    let (args, _) = args.rsplit_once(')')?;
    Some((
        name,
        if args.is_empty() {
            Vec::new()
        } else {
            args.split(',').map(last).collect()
        },
    ))
}

fn decode(air: &str) -> Option<(&str, [u32; 3], Element, bool, u32)> {
    use Coordinate::*;
    let definitions: Vec<_> = air
        .lines()
        .filter(|line| line.starts_with("define "))
        .collect();
    let header = definitions.first()?;
    let (_, signature) = header.split_once("define void @")?;
    let (entry, parameters) = signature.split_once('(')?;
    let (parameters, _) = parameters.rsplit_once(')')?;
    let parsed: Vec<_> = parameters.split(',').collect();
    let [left, right, output, group] = parsed.as_slice() else {
        return None;
    };
    if ![left, right, output]
        .iter()
        .all(|arg| arg.trim().starts_with("ptr addrspace(1) "))
        || !group.trim().starts_with("<2 x i32> ")
    {
        return None;
    }
    let args = [last(left), last(right), last(output)];
    let group = last(group);
    let mut slots = [None; 3];
    let mut names = [""; 3];
    let mut group_metadata = false;
    let kernel_root = air
        .lines()
        .find_map(|line| line.strip_prefix("!air.kernel = !{!"))?
        .strip_suffix('}')?;
    let metadata = |id: &str| {
        air.lines()
            .find_map(|line| line.strip_prefix(&format!("!{id} = !{{")))
    };
    let kernel = metadata(kernel_root)?.strip_suffix('}')?;
    let (function, argument_list) = kernel.rsplit_once(',')?;
    if function.split(',').next()? != format!("ptr @{entry}") {
        return None;
    }
    let argument_list = metadata(argument_list.trim().strip_prefix('!')?)?.strip_suffix('}')?;
    for reference in argument_list.split(',') {
        let record = metadata(reference.trim().strip_prefix('!')?)?;
        let (index, fields) = record.split_once(',')?;
        let index: usize = index.strip_prefix("i32 ")?.parse().ok()?;
        if index == 3 && fields.contains("!\"air.threadgroup_position_in_grid\"") {
            group_metadata = true;
            continue;
        }
        if index >= 3
            || slots[index].is_some()
            || !fields.contains("!\"air.tensor\"")
            || !fields.contains("!\"air.address_space\", i32 1")
        {
            return None;
        }
        let (_, slot) = fields.split_once("!\"air.location_index\", i32 ")?;
        slots[index] = Some(slot.split_once(", i32 1,")?.0.parse::<u32>().ok()?);
        let (_, name) = fields.split_once("!\"air.arg_type_name\", !\"tensor<")?;
        names[index] = name.split_once(", dextents<int, 2>>\"")?.0;
    }
    let slots = [slots[0]?, slots[1]?, slots[2]?];
    if !group_metadata
        || slots.iter().any(|slot| *slot >= 31)
        || slots[0] == slots[1]
        || slots[0] == slots[2]
        || slots[1] == slots[2]
    {
        return None;
    }
    let (element, scalar, result) = match names {
        ["half", "half", "float"] => (Element::F16, "f16", "f32"),
        ["bfloat", "bfloat", "float"] => (Element::BF16, "b16", "f32"),
        ["char", "char", "int"] => (Element::I8, "i8", "i32"),
        ["uchar", "uchar", "uint"] => (Element::U8, "u8", "u32"),
        _ => return None,
    };
    let mut aliases = BTreeMap::<&str, &str>::new();
    let mut views = BTreeMap::<&str, View>::new();
    let mut pointers = BTreeMap::new();
    let mut extracted = BTreeMap::new();
    let mut coordinates = BTreeMap::from([("0", Zero)]);
    let mut desc = None;
    let mut simd = None;
    let mut mode = None;
    let mut inner = 0;
    let mut copied = false;
    let mut direct = false;
    let mut coop_state = 0;
    let mut coop_storage = None;
    let mut coop_accumulator = None;
    let mut coop_size = None;
    let resolve = |value, aliases: &BTreeMap<_, _>| aliases.get(value).copied().unwrap_or(value);
    let matching_view =
        |value, aliases: &BTreeMap<_, _>, views: &BTreeMap<_, View>, index: usize| {
            let pair = [(Zero, GroupY), (GroupX, Zero), (GroupX, GroupY)][index];
            views
                .get(resolve(value, aliases))
                .is_some_and(|view| view.matches(args[index], pair.0, pair.1))
        };
    let mut lines = air.lines().skip_while(|line| line != header).skip(1);
    if lines.next()?.trim() != "entry:" {
        return None;
    }
    for raw in lines {
        let line = raw.trim();
        if line == "}" {
            break;
        }
        let (target, body) = line
            .split_once(" = ")
            .map_or((None, line), |(id, body)| (Some(id), body));
        if let Some(ty) = body.strip_prefix("alloca ") {
            let slot = target?;
            if ty.starts_with("%\"struct.metal::tensor.") {
                views.insert(slot, View::default());
            } else if ty == "%\"struct.mpp::tensor_ops::matmul2d_descriptor\", align 4"
                && desc.is_none()
            {
                desc = Some(slot);
            } else if ty.starts_with("i8, i64 ")
                && ty.ends_with(", align 4")
                && ty.split(',').nth(1).map(last) == coop_size
                && coop_size.is_some()
            {
                coop_storage = Some(slot);
            } else {
                return None;
            }
        } else if let Some(alias) = body
            .strip_prefix("bitcast ptr ")
            .and_then(|part| part.strip_suffix(" to ptr"))
        {
            aliases.insert(target?, resolve(alias, &aliases));
        } else if let Some(parts) = body.strip_prefix("extractelement <2 x i32> ") {
            let (value, axis) = parts.split_once(',')?;
            if value != group {
                return None;
            }
            extracted.insert(
                target?,
                match last(axis) {
                    "0" => GroupX,
                    "1" => GroupY,
                    _ => return None,
                },
            );
        } else if let Some(value) = body
            .strip_prefix("shl i32 ")
            .and_then(|part| part.strip_suffix(", 4"))
        {
            coordinates.insert(target?, *extracted.get(value)?);
        } else if let Some(gep) =
            body.strip_prefix("getelementptr inbounds %\"struct.metal::tensor.")
        {
            let (_, operands) = gep.split_once("\", ptr ")?;
            let (view, path) = operands.split_once(", ")?;
            if !views.contains_key(view) {
                return None;
            }
            let field = match path {
                "i64 0, i32 1" => None,
                "i64 0, i32 0, i32 0, i32 0, i32 0, i64 0" => Some(0),
                "i64 0, i32 0, i32 0, i32 0, i32 0, i64 1" => Some(1),
                _ => return None,
            };
            pointers.insert(target?, (view, field));
        } else if let Some(store) = body.strip_prefix("store ") {
            let (value, ptr) = store.split_once(", ptr ")?;
            let (ptr, _) = ptr.split_once(',')?;
            let (view, field) = *pointers.get(ptr)?;
            let view = views.get_mut(view)?;
            if let Some(field) = field {
                view.coordinates[field] = Some(*coordinates.get(value.strip_prefix("i32 ")?)?);
            } else {
                let value = value.strip_prefix("ptr addrspace(1) ")?;
                if !args.contains(&value) {
                    return None;
                }
                view.backing = Some(value);
            }
        } else if body.contains("call ") {
            let (name, operands) = call(body)?;
            let arg = |index| operands.get(index).copied();
            match name {
                "llvm.lifetime.start.p0" | "llvm.lifetime.end.p0" => continue,
                "air.get_simdgroup_size.i32" if operands.is_empty() && simd.is_none() => {
                    simd = target
                }
                "llvm.memcpy.p0.p0.i64"
                    if !copied
                        && operands.len() == 4
                        && Some(resolve(arg(0)?, &aliases)) == desc
                        && arg(2) == Some("20")
                        && arg(3) == Some("false") =>
                {
                    let initializer = air
                        .lines()
                        .find(|line| line.starts_with(&format!("{} = ", arg(1).unwrap())))?;
                    let (_, value) = initializer.split_once(
                        " constant %\"struct.mpp::tensor_ops::matmul2d_descriptor\" ",
                    )?;
                    let value = value.strip_prefix("{ i32 16, i32 16, i32 ")?;
                    let (extent, options) = value.split_once(", i8 0, i8 0, i8 0, i32 ")?;
                    inner = u32::try_from(extent.parse::<i32>().ok()?).ok()?;
                    mode = match options {
                        "0 }" => Some(false),
                        "1 }" if inner == 16 => Some(true),
                        _ => return None,
                    };
                    copied = true;
                }
                name if name == format!("{DIRECT}{scalar}_dv_{scalar}_dv_{result}")
                    && !direct
                    && mode == Some(false) =>
                {
                    if operands.len() != 8
                        || arg(0) != desc
                        || arg(2) != Some("1")
                        || arg(4) != Some("1")
                        || arg(6) != Some("1")
                        || arg(7) != simd
                        || ![1, 3, 5].into_iter().enumerate().all(|(index, operand)| {
                            matching_view(operands[operand], &aliases, &views, index)
                        })
                    {
                        return None;
                    }
                    direct = true;
                }
                name if name.ends_with(".MTL_SIZEAS")
                    && name.contains("cooperative_tensor")
                    && operands.is_empty() =>
                {
                    coop_size = target
                }
                name if name.starts_with(COOP) && matches!(element, Element::F16) => {
                    if operands.get(..8)? != ["2", "16", "16", "16", "0", "0", "0", "1"]
                        || arg(8) != coop_storage
                        || coop_storage.is_none()
                    {
                        return None;
                    }
                    match (&name[COOP.len()..], coop_state) {
                        ("init", 0)
                            if operands.len() == 13
                                && arg(12) == simd
                                && operands[9..12] == ["268435472", "268435472", "268435488"] =>
                        {
                            coop_state = 1
                        }
                        ("load_dv_f32", 1)
                            if operands.len() == 16
                                && arg(15) == simd
                                && operands[10..15]
                                    == ["1", "2", "268435472", "268435472", "268435488"]
                                && matching_view(arg(9)?, &aliases, &views, 2) =>
                        {
                            coop_state = 2
                        }
                        ("get_element_pointer", 2)
                            if operands.get(9..)?
                                == ["-1", "268435472", "268435472", "268435488"] =>
                        {
                            coop_accumulator = target;
                            coop_state = 3;
                        }
                        ("store_dv_f32", 4)
                            if operands.get(10..15)?
                                == ["1", "268435472", "268435472", "268435488", simd?]
                                && operands.len() == 15
                                && matching_view(arg(9)?, &aliases, &views, 2) =>
                        {
                            coop_state = 5
                        }
                        _ => return None,
                    }
                }
                name if name == format!("{COOPERATIVE}{scalar}_dv_{scalar}_{result}")
                    && coop_state == 3 =>
                {
                    if mode != Some(true)
                        || operands.len() != 7
                        || arg(0) != desc
                        || arg(2) != Some("1")
                        || arg(4) != Some("1")
                        || arg(5) != coop_accumulator
                        || arg(6) != simd
                        || !matching_view(arg(1)?, &aliases, &views, 0)
                        || !matching_view(arg(3)?, &aliases, &views, 1)
                    {
                        return None;
                    }
                    coop_state = 4;
                }
                _ => return None,
            }
        } else if body != "ret void" {
            return None;
        }
    }
    if direct && definitions.len() == 1 && coop_state == 0 {
        return Some((entry, slots, element, false, inner));
    }
    if !direct
        && coop_state == 5
        && definitions.len() == 3
        && definitions[1..].iter().all(|definition| {
            definition.starts_with("define internal fastcc i64 @")
                && (definition.contains(".MTL_SIZEAS()")
                    || definition.contains("thread_storage_sizeEv()"))
        })
    {
        return Some((entry, slots, element, true, inner));
    }
    None
}

pub(super) fn translate(air: &str) -> Result<(Vec<u8>, Vec<u8>), String> {
    let (name, slots, element, accumulate, inner) =
        decode(air).ok_or("Unsupported Metal tensor matmul2d graph")?;
    let bindings: Vec<_> = slots.into_iter().enumerate().map(|(index, slot)| json!({
        "kind": "Buffer", "metal_index": slot, "param_index": index,
        "descriptor": {"set": 0, "binding": slot, "count": 1},
        "address_space": 1, "declared_size": 272, "type_name": "garnet_tensor_descriptor_v1",
        "access": if index == 2 { "ReadWrite" } else { "ReadOnly" }, "extent": "Unbounded"
    })).collect();
    let metadata = json!({"trimmed_from_reflection_version": 66, "stage": "Kernel", "entry_point": name,
        "bindings": bindings, "local_size": [32, 1, 1], "kernel_dispatch": "Workgroups", "tensor_matrix": element.name()});
    Ok((
        shader::emit(name, slots, element, accumulate, inner),
        serde_json::to_vec(&metadata).map_err(|error| error.to_string())?,
    ))
}
