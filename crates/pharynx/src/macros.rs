macro_rules! name {
    ($($arg:tt)*) => {
        $crate::file::Name::of(format_args!($($arg)*))
    };
}
