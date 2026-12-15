//! Integration tests for API JSON schemas, rounding, and error contract (Task A3).

use anpr::api_types::{ApiError, PlateResult, RecognitionResponse, ServiceError, round_ms};
use anpr::image_input::InvalidImage;
use serde_json::json;
use time::macros::datetime;

#[test]
fn plate_result_valid() {
    let res = PlateResult::new("RJ09GA0165", None, 31.42);
    assert_eq!(res.plate, "RJ09GA0165");
    assert_eq!(res.vehicle_box, None);
    assert_eq!(res.execution_time_ms, 31.42);
}

#[test]
fn recognition_response_valid() {
    let resp = RecognitionResponse::new(
        vec![PlateResult::new("RJ09GA0165", None, 123.45)],
        0,
        123.45,
    );
    assert_eq!(resp.execution_time_ms, 123.45);
    assert_eq!(resp.results.len(), 1);
    assert_eq!(resp.results[0].plate, "RJ09GA0165");
    assert_eq!(resp.results[0].execution_time_ms, 123.45);

    let default_json: RecognitionResponse =
        serde_json::from_str(r#"{"execution_time_ms": 1.0}"#).expect("deserialize defaults");
    assert_eq!(default_json.human_count, 0);
    assert!(default_json.results.is_empty());
}

#[test]
fn recognition_response_and_plate_result_round_ms_to_2_dp() {
    assert_eq!(round_ms(31.4159), 31.42);
    assert_eq!(round_ms(-0.001), 0.0);
    assert_eq!(round_ms(f64::NAN), 0.0);

    let resp = RecognitionResponse {
        results: vec![PlateResult {
            plate: "MH12AB1234".to_owned(),
            vehicle_box: Some([10, 20, 300, 400]),
            execution_time_ms: 12.3456,
        }],
        human_count: 2,
        execution_time_ms: 12.3456,
    };
    let val = serde_json::to_value(&resp).expect("serialize response");
    assert_eq!(
        val,
        json!({
            "results": [{
                "plate": "MH12AB1234",
                "vehicle_box": [10, 20, 300, 400],
                "execution_time_ms": 12.35
            }],
            "human_count": 2,
            "execution_time_ms": 12.35
        })
    );

    // vehicle_box: None must serialize as null (matching Pydantic BaseModel).
    let no_box = PlateResult::new("DL01CA0001", None, 5.0);
    let no_box_json = serde_json::to_string(&no_box).expect("serialize plate result");
    assert_eq!(
        no_box_json,
        r#"{"plate":"DL01CA0001","vehicle_box":null,"execution_time_ms":5.0}"#
    );
}

#[test]
fn api_error_json_key_order_and_utc_microseconds_z_timestamp() {
    let dt = datetime!(2026-12-15 19:15:22.042007 UTC);
    let err = ApiError::with_timestamp(
        400,
        "Uploaded image file is empty.",
        "InvalidImageError",
        None,
        dt,
    );
    let raw = serde_json::to_string(&err).expect("serialize ApiError");
    assert_eq!(
        raw,
        concat!(
            r#"{"success":false,"status_code":400,"message":"Uploaded image file is empty.","#,
            r#""error_type":"InvalidImageError","details":null,"#,
            r#""timestamp":"2026-12-15T19:15:22.042007Z"}"#
        )
    );

    // Live constructor produces a valid UTC timestamp with 6 microsecond digits and Z.
    let live = ApiError::new(500, "boom", "InternalServerError", None);
    assert!(!live.success);
    assert_eq!(live.timestamp.len(), 27);
    assert!(live.timestamp.ends_with('Z'));
    assert_eq!(&live.timestamp[10..11], "T");
    assert_eq!(&live.timestamp[19..20], ".");
    assert!(live.timestamp[20..26].chars().all(|c| c.is_ascii_digit()));
}

#[test]
fn anpr_service_error_and_invalid_image_error_map_to_api_error() {
    let base = ServiceError::new("Base error message", 500);
    assert_eq!(base.message, "Base error message");
    assert_eq!(base.status_code, 500);
    assert_eq!(base.to_string(), "Base error message");

    let img_err = InvalidImage::new("Unsupported image format");
    assert_eq!(img_err.status_code(), 400);
    assert_eq!(img_err.message(), "Unsupported image format");

    let api_from_img = ApiError::from(&img_err);
    assert!(!api_from_img.success);
    assert_eq!(api_from_img.status_code, 400);
    assert_eq!(api_from_img.message, "Unsupported image format");
    assert_eq!(api_from_img.error_type, "InvalidImageError");
    assert_eq!(api_from_img.details, None);

    let val_err =
        ApiError::validation_error(json!([{"loc": ["body", "file"], "msg": "Field required"}]));
    assert_eq!(val_err.status_code, 422);
    assert_eq!(val_err.message, "Request validation error.");
    assert_eq!(val_err.error_type, "RequestValidationError");
    assert!(val_err.details.is_some());

    let internal = ApiError::internal_server_error();
    assert_eq!(internal.status_code, 500);
    assert_eq!(internal.message, "An internal server error occurred.");
    assert_eq!(internal.error_type, "InternalServerError");
}
