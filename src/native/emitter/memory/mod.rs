use super::*;
mod byte_array_scalar;
mod device_addr;
mod gep;
mod index_ptr;
mod store;
mod word_access;

pub(in crate::native::emitter) use word_access::RawWordPointer;
