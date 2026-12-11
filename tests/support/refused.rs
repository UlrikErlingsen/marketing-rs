// Compare a result with the refusal message a test expects: `assert_eq!(call(), Refused("..."))`.
// The comparison reads the message only; tests of the kind use `Error::kind`.

#[derive(Debug)]
pub struct Refused(pub &'static str);

impl<T> PartialEq<Refused> for Result<T, marketing::Error> {
    fn eq(&self, other: &Refused) -> bool {
        matches!(self, Err(e) if e.to_string() == other.0)
    }
}
