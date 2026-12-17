from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_task_headroom.py")
t = p.read_text(encoding="utf-8")

# per_event_metrics returns (metrics, prediction) and does not store arrays
old = '''def per_event_metrics(
    model: q2.ResidualMLP,
    x_standardizer: bc.Standardizer,
    y_standardizer: bc.Standardizer,
    test: dict,
    seed: int,
) -> dict:'''
new = '''def per_event_metrics(
    model: q2.ResidualMLP,
    x_standardizer: bc.Standardizer,
    y_standardizer: bc.Standardizer,
    test: dict,
    seed: int,
) -> tuple[dict, np.ndarray]:'''
assert old in t
t = t.replace(old, new, 1)
old = '''    output = {
        "normalised_error": q2.error_from_squared(squared),
        "identity_error": q2.error_from_squared(identity_squared),
        "ratio_to_identity": ratio,
        "prediction_standardised": mean_std,
    }
    if log_std_std is not None:
        sigma_raw = np.exp(log_std_std) * np.asarray(y_standardizer.scale, dtype=np.float64)
        output["calibration"] = q2.calibration_metrics(prediction, sigma_raw, truth)
    return output'''
new = '''    output = {
        "normalised_error": q2.error_from_squared(squared),
        "identity_error": q2.error_from_squared(identity_squared),
        "ratio_to_identity": ratio,
        "log_std_standardised": None if log_std_std is None else None,
    }
    if log_std_std is not None:
        sigma_raw = np.exp(log_std_std) * np.asarray(y_standardizer.scale, dtype=np.float64)
        output["calibration"] = q2.calibration_metrics(prediction, sigma_raw, truth)
    return output, mean_std'''
assert old in t
t = t.replace(old, new, 1)

# main: unpack tuples and keep predictions in local variables
old = '''            per_event = per_event_metrics(
                point_model, x_standardizer, y_standardizer, test, seed
            )
            posterior = per_event_metrics(
                gauss_model, x_standardizer, y_standardizer, test, seed
            )
            record["per_event"] = per_event
            record["posterior"] = posterior
            # ensemble masses: point map and posterior sampling
            point_events = y_standardizer.inverse(per_event["prediction_standardised"])
            mean_std = posterior["prediction_standardised"]'''
new = '''            per_event, point_pred = per_event_metrics(
                point_model, x_standardizer, y_standardizer, test, seed
            )
            posterior, mean_std = per_event_metrics(
                gauss_model, x_standardizer, y_standardizer, test, seed
            )
            record["per_event"] = per_event
            record["posterior"] = posterior
            # ensemble masses: point map and posterior sampling
            point_events = y_standardizer.inverse(point_pred)'''
assert old in t
t = t.replace(old, new, 1)
t = t.replace('''    for name, getter in (("mass", bc.mass_of), ("pair_pt", bc.pair_pt)):''',
              '''    for name, getter in (("mass", bc.mass_of), ("pair_pt", bc.pair_pt)):''')
# json: sanitise
t = t.replace('''        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\\n", encoding="utf-8"''',
              '''        json.dumps(bc.as_jsonable(payload), indent=2, sort_keys=True, default=float) + "\\n", encoding="utf-8"''')
# remove the stale placeholder key
t = t.replace('        "log_std_standardised": None if log_std_std is None else None,\n', '')
p.write_text(t, encoding="utf-8")
print("H1 patched")
