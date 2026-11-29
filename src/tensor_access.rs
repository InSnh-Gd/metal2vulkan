use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

const ACCESS: &str = "@air.get_data_pointer_typed_global_tensor.s.i32.global";
const MARKER: &str = "garnet_tensor_descriptor_v1";

fn last_value(text: &str) -> Result<&str, String> {
    let value = text.split_ascii_whitespace().last().unwrap_or_default();
    if value.starts_with('%')
        && value[1..]
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
    {
        Ok(value)
    } else {
        Err("Expected an AIR tensor SSA value".into())
    }
}

pub fn lower_tensor_accesses(air: &str) -> Result<String, String> {
    if !air.contains(ACCESS) {
        return Err("No supported strided tensor access".into());
    }
    if !air.contains("!air.kernel =")
        || air.contains("@__tensorops_impl_")
        || air.contains("garnet.tensor.")
        || air.contains(MARKER)
    {
        return Err("Unsupported tensor access module".into());
    }
    let entry = crate::meta::entry_name(air, "kernel").ok_or("Missing tensor kernel entry")?;
    let mut bindings = BTreeMap::new();
    let mut tensor_parameters = BTreeSet::new();
    let mut rewritten_metadata = String::new();
    for line in air.lines() {
        if line.starts_with('!') && line.contains("!\"air.tensor\"") {
            let (prefix, ty) = line
                .split_once("!\"air.arg_type_name\", !\"")
                .ok_or("Missing tensor type metadata")?;
            let (_, suffix) = ty
                .split_once('"')
                .ok_or("Unterminated tensor type metadata")?;
            writeln!(rewritten_metadata, "{}!\"air.arg_type_name\", !\"{MARKER}\"{suffix}",
                prefix.replace("!\"air.tensor\"", "!\"air.buffer\", !\"air.arg_type_size\", i32 272, !\"air.arg_type_align_size\", i32 8")).unwrap();
        } else {
            writeln!(rewritten_metadata, "{line}").unwrap();
        }
    }
    let metadata = crate::meta::parse_air_kernel_meta(&rewritten_metadata)
        .ok_or("Invalid tensor kernel metadata")?;
    for line in air.lines() {
        if line.starts_with("define ") {
            let (_, parameters) = line
                .split_once(&format!("@{entry}("))
                .ok_or("Tensor helpers are unsupported")?;
            let parameters = parameters
                .rsplit_once(')')
                .ok_or("Unsupported tensor entry signature")?
                .0;
            for (index, parameter) in parameters.split(',').enumerate() {
                if metadata.buffer_type_name(index as u32) == Some(MARKER) {
                    tensor_parameters.insert(last_value(parameter)?);
                }
            }
        }
    }
    if tensor_parameters.is_empty() {
        return Err("No tensor parameter in the kernel signature".into());
    }
    let mut helpers = BTreeSet::new();
    let mut output = String::new();
    let mut count = 0;
    for raw in rewritten_metadata.lines() {
        let line = raw.trim();
        if let Some((assignment, call)) = line.split_once(ACCESS) {
            if line.starts_with("declare ") {
                continue;
            }
            let (result, prefix) = assignment
                .split_once(" = ")
                .ok_or("Unsupported tensor pointer call")?;
            if prefix != "call ptr addrspace(1) " && prefix != "tail call ptr addrspace(1) " {
                return Err("Unsupported tensor pointer signature".into());
            }
            let (arguments, tail) = call
                .strip_prefix('(')
                .ok_or("Tensor pointer has no arguments")?
                .rsplit_once(')')
                .ok_or("Invalid tensor pointer arguments")?;
            if tail.contains('(') {
                return Err("Unsupported tensor pointer tail".into());
            }
            let fields: Vec<_> = arguments.split(',').map(str::trim).collect();
            let [record, rank, coordinates, slice] = fields.as_slice() else {
                return Err("Tensor pointer arity".into());
            };
            let rank: usize = rank
                .strip_prefix("i16 ")
                .and_then(|value| value.parse().ok())
                .ok_or("Dynamic tensor rank")?;
            if !(1..=16).contains(&rank) || !matches!(*slice, "i8 0" | "i8 1") {
                return Err("Unsupported tensor rank or slicing mode".into());
            }
            let record = last_value(record)?;
            if !tensor_parameters.contains(record) {
                return Err("Tensor intrinsic requires a tensor parameter".into());
            }
            let coordinates = last_value(coordinates)?;
            let name = format!("%garnet.tensor.{count}");
            count += 1;
            writeln!(
                output,
                "  {name}.base = load i64, ptr addrspace(1) {record}, align 8"
            )
            .unwrap();
            let mut address = format!("{name}.base");
            writeln!(
                output,
                "  {name}.rp = getelementptr i32, ptr addrspace(1) {record}, i64 66"
            )
            .unwrap();
            writeln!(
                output,
                "  {name}.rank = load i32, ptr addrspace(1) {name}.rp, align 4"
            )
            .unwrap();
            writeln!(output, "  {name}.rank.ok = icmp eq i32 {name}.rank, {rank}").unwrap();
            let mut valid = format!("{name}.rank.ok");
            for dim in 0..rank {
                let axis = format!("{name}.axis{dim}");
                writeln!(
                    output,
                    "  {axis}.ip = getelementptr i32, ptr {coordinates}, i64 {dim}"
                )
                .unwrap();
                writeln!(output, "  {axis}.i = load i32, ptr {axis}.ip, align 4").unwrap();
                writeln!(output, "  {axis}.w = sext i32 {axis}.i to i64").unwrap();
                writeln!(
                    output,
                    "  {axis}.ep = getelementptr i64, ptr addrspace(1) {record}, i64 {}",
                    dim + 1
                )
                .unwrap();
                writeln!(
                    output,
                    "  {axis}.e = load i64, ptr addrspace(1) {axis}.ep, align 8"
                )
                .unwrap();
                writeln!(
                    output,
                    "  {axis}.sp = getelementptr i64, ptr addrspace(1) {record}, i64 {}",
                    dim + 17
                )
                .unwrap();
                writeln!(
                    output,
                    "  {axis}.s = load i64, ptr addrspace(1) {axis}.sp, align 8"
                )
                .unwrap();
                writeln!(output, "  {axis}.o = mul i64 {axis}.w, {axis}.s").unwrap();
                writeln!(output, "  {axis}.a = add i64 {address}, {axis}.o").unwrap();
                writeln!(output, "  {axis}.in = icmp ult i64 {axis}.w, {axis}.e").unwrap();
                writeln!(output, "  {axis}.ok = and i1 {valid}, {axis}.in").unwrap();
                address = format!("{axis}.a");
                valid = format!("{axis}.ok");
            }
            bindings.insert(result, (address, valid, record));
            continue;
        }
        if line == "}" {
            bindings.clear();
        }
        if let Some((result, rest)) = line.split_once(" = bitcast ptr addrspace(1) ") {
            if let Some((input, "ptr addrspace(1)")) = rest.split_once(" to ") {
                if let Some(binding) = bindings.get(input).cloned() {
                    bindings.insert(result, binding);
                    continue;
                }
            }
        }
        if let Some((result, load)) = line.split_once(" = load ") {
            if let Some((ty, input)) = load.split_once(", ptr addrspace(1) ") {
                if let Some((address, valid, record)) =
                    bindings.get(input.split(',').next().unwrap())
                {
                    let (suffix, align, zero) = match ty {
                        "float" => ("f32", 4, "0.0"),
                        "half" => ("f16", 2, "0xH0000"),
                        "i32" => ("i32", 4, "0"),
                        "i16" => ("i16", 2, "0"),
                        "i8" => ("i8", 1, "0"),
                        _ => return Err(format!("Unsupported tensor element {ty}")),
                    };
                    helpers.insert((ty, suffix, align, zero));
                    writeln!(output, "  {result} = call {ty} @garnet.tensor.load.{suffix}(i64 {address}, i1 {valid}, ptr addrspace(1) {record})").unwrap();
                    continue;
                }
            }
        }
        if line
            .split(|ch: char| !(ch.is_ascii_alphanumeric() || "%._-".contains(ch)))
            .any(|token| bindings.contains_key(token))
        {
            return Err("Tensor element pointer escapes the supported load form".into());
        }
        if !line.starts_with("define ")
            && line
                .split(|ch: char| !(ch.is_ascii_alphanumeric() || "%._-".contains(ch)))
                .any(|token| tensor_parameters.contains(token))
        {
            return Err("Tensor parameter escapes the supported access form".into());
        }
        writeln!(output, "{raw}").unwrap();
    }
    if count == 0 {
        return Err("No tensor access calls".into());
    }
    for (ty, suffix, align, zero) in helpers {
        writeln!(output, "\ndefine internal {ty} @garnet.tensor.load.{suffix}(i64 %address, i1 %valid, ptr addrspace(1) %descriptor) {{
entry:
  %size_slot = getelementptr i32, ptr addrspace(1) %descriptor, i64 67
  %size = load i32, ptr addrspace(1) %size_slot, align 4
  %type_ok = icmp eq i32 %size, {align}
  %safe = and i1 %valid, %type_ok
  br i1 %safe, label %read, label %merge
read:
  %pointer = inttoptr i64 %address to ptr addrspace(1)
  %value = load {ty}, ptr addrspace(1) %pointer, align {align}
  br label %merge
merge:
  %result = phi {ty} [ {zero}, %entry ], [ %value, %read ]
  ret {ty} %result
}}").unwrap();
    }
    Ok(output)
}
