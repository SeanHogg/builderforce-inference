//! The whole-number fields of a manifest (`tenantId`, `files[].bytes`, `metrics.rows`), read
//! as BuilderForce's TypeScript reads them. `JSON.parse` cannot tell `6` from `6.0`, so the
//! TypeScript host accepts an integral float token; serde's integer parse refuses it. Both
//! readers hold to the shared golden fixture, so bfi reads a JSON number with no fractional
//! part as the whole number it is, and refuses a fractional one, a string, or anything else.
//! The range each field may take is checked by the stored-manifest gate
//! ([`super::ArtifactManifest::from_json_in`]).

use serde::de::Error;
use serde::{Deserialize, Deserializer};

/// JS `Number.MAX_SAFE_INTEGER` (2^53 - 1): the largest whole number the TypeScript host's
/// `Number.isSafeInteger` accepts, so a value one reader accepts the other never refuses.
pub const MAX_SAFE_INTEGER: u64 = 9_007_199_254_740_991;

/// A JSON number as a whole number: an integer token, or a float token with no fractional
/// part. A float far outside any integer range saturates, so the caller's range check
/// refuses it.
fn whole<'de, D: Deserializer<'de>>(d: D) -> Result<i128, D::Error> {
    let n = serde_json::Number::deserialize(d)?;
    if let Some(u) = n.as_u64() {
        return Ok(i128::from(u));
    }
    if let Some(i) = n.as_i64() {
        return Ok(i128::from(i));
    }
    let f = n.as_f64().ok_or_else(|| D::Error::custom(format!("{n} is not a number")))?;
    if !f.is_finite() || f.fract() != 0.0 {
        return Err(D::Error::custom(format!("{n} is not a whole number")));
    }
    // `as` saturates: a huge integral float becomes i128::MIN/MAX and fails the conversions below.
    Ok(f as i128)
}

/// A non-negative whole number ([`whole`]) as `u64`.
pub(crate) fn whole_u64<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let n = whole(d)?;
    u64::try_from(n).map_err(|_| D::Error::custom(format!("{n} is not a non-negative whole number")))
}

/// A whole number ([`whole`]) as `i64`.
pub(crate) fn whole_i64<'de, D: Deserializer<'de>>(d: D) -> Result<i64, D::Error> {
    let n = whole(d)?;
    i64::try_from(n).map_err(|_| D::Error::custom(format!("{n} is out of the whole-number range")))
}

/// Whether `n` is within ±[`MAX_SAFE_INTEGER`] (`Number.isSafeInteger`).
pub(crate) fn is_safe_integer(n: i64) -> bool {
    n.unsigned_abs() <= MAX_SAFE_INTEGER
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Deserialize)]
    struct U(#[serde(deserialize_with = "whole_u64")] u64);
    #[derive(Debug, Deserialize)]
    struct I(#[serde(deserialize_with = "whole_i64")] i64);

    fn u(json: &str) -> Result<u64, String> {
        serde_json::from_str::<U>(json).map(|v| v.0).map_err(|e| e.to_string())
    }
    fn i(json: &str) -> Result<i64, String> {
        serde_json::from_str::<I>(json).map(|v| v.0).map_err(|e| e.to_string())
    }

    #[test]
    fn regression_an_integral_float_reads_as_its_whole_number() {
        // regression: `6.0` was refused by serde, while TypeScript (JSON.parse) reads it as 6.
        assert_eq!(u("6.0"), Ok(6));
        assert_eq!(u("6"), Ok(6));
        assert_eq!(i("-7.0"), Ok(-7));
        assert_eq!(u("0.0"), Ok(0));
        assert_eq!(i("9007199254740992"), Ok(9_007_199_254_740_992), "range is the gate's check, not the parse's");
    }

    #[test]
    fn regression_a_number_token_reads_as_the_nearest_double_as_json_parse_does() {
        // regression: serde_json's default float parse may land one ulp off the nearest
        // double; with `float_roundtrip` (bfi-runtime's Cargo.toml) it reads as JSON.parse
        // does, so excess digits that round to a whole number are that whole number.
        assert_eq!(u("5.9999999999999999"), Ok(6));
        assert_eq!(i("-6.0000000000000001"), Ok(-6));
        assert_eq!(serde_json::from_str::<f64>("0.1").unwrap().to_bits(), 0.1_f64.to_bits());
        assert_eq!(serde_json::from_str::<f64>("1e-400").unwrap(), 0.0, "an underflow is 0, as in JS");
        assert!(serde_json::from_str::<f64>("1e400").is_err(), "an overflow is refused (JS reads Infinity, which the TS reader refuses)");
    }

    #[test]
    fn a_fraction_a_string_or_a_negative_size_is_refused() {
        for bad in ["6.5", "\"6\"", "-1", "-1.0", "1e300", "null", "true"] {
            assert!(u(bad).is_err(), "{bad}");
        }
        for bad in ["1.5", "\"1\"", "1e300"] {
            assert!(i(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn is_safe_integer_is_plus_or_minus_two_to_the_53_minus_one() {
        assert!(is_safe_integer(9_007_199_254_740_991) && is_safe_integer(-9_007_199_254_740_991) && is_safe_integer(0));
        assert!(!is_safe_integer(9_007_199_254_740_992) && !is_safe_integer(-9_007_199_254_740_992));
        assert!(!is_safe_integer(i64::MIN), "unsigned_abs never overflows");
    }
}
