"""Synthetic FD003 fixtures only; no dataset modification or model fitting."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from reliabilityml import fd003_foundation as f
from reliabilityml.evaluation import select_observation_rows
from reliabilityml.features import SENSORS as FD001_SENSORS


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "configs/evaluation/fd003-v1"
CONSTANT_SENSORS = ("sensor_16", "sensor_18", "sensor_19")


def synthetic_history(lengths):
    rows = []
    for engine_id, length in sorted(lengths.items()):
        for cycle in range(1, length + 1):
            row = {
                "engine_id": engine_id,
                "cycle": cycle,
                "setting_1": 0.1 * ((engine_id + cycle) % 7),
                "setting_2": 0.01 * (engine_id % 5 + cycle),
                "setting_3": 100.0,
            }
            for index in range(1, 22):
                sensor = f"sensor_{index}"
                row[sensor] = 0.0 if sensor in CONSTANT_SENSORS else float(
                    engine_id * 1.7 + cycle * 0.3 + index * 0.01
                )
            row.update(rul=-999, final_cycle=1e12)
            rows.append(row)
    return pd.DataFrame(rows)


def small_history():
    return synthetic_history({1: 36, 2: 37, 3: 38, 4: 39, 5: 40, 6: 41})


def frozen_for(history):
    splits, endpoints = f.freeze_splits_and_endpoints(history, history)
    return {"splits.json": splits, "endpoints.json": endpoints}, splits, endpoints


def raw_bytes(history):
    raw = history.rename(columns={"engine_id": "unit_id"}).loc[:, f.HISTORY_COLUMNS]
    return raw.to_csv(sep=" ", header=False, index=False, float_format="%.10g").encode("ascii")


def expected_files_for(train_data, test_data, rul_values):
    histories = {}
    for name, data in (("train_FD003.txt", train_data), ("test_FD003.txt", test_data)):
        frame = pd.read_csv(io.BytesIO(data), sep=r"\s+", header=None)
        lengths = frame.groupby(0).size()
        histories[name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "rows": int(frame.shape[0]),
            "columns": int(frame.shape[1]),
            "engines": int(frame[0].nunique()),
            "minimum_engine_cycles": int(lengths.min()),
            "maximum_engine_cycles": int(lengths.max()),
        }
    histories["RUL_FD003.txt"] = {
        "sha256": hashlib.sha256(rul_values).hexdigest(),
        "rows": len([line for line in rul_values.splitlines() if line.strip()]),
        "columns": 1,
        "engines": len([line for line in rul_values.splitlines() if line.strip()]),
    }
    return histories


def test_frozen_split_and_endpoint_replay_is_deterministic_engine_disjoint():
    history = synthetic_history({engine: 38 + engine % 5 for engine in range(1, 101)})
    splits, endpoints = f.freeze_splits_and_endpoints(history, history)
    again = f.freeze_splits_and_endpoints(history.copy(), history.copy())
    assert (splits, endpoints) == again
    assert splits["seed"] == 42 and splits["dataset"] == "FD003"
    assert [len(fold["check_ids"]) for fold in splits["folds"]] == [34, 33, 33]
    seen = []
    for fold in splits["folds"]:
        payload = {key: value for key, value in fold.items() if key != "sha256"}
        assert f.canonical_sha256(payload) == fold["sha256"]
        assert set(fold["fit_ids"]).isdisjoint(fold["check_ids"])
        assert set(fold["fit_ids"]) | set(fold["check_ids"]) == set(range(1, 101))
        seen.extend(fold["check_ids"])
        context = endpoints["contexts"][f"cv_fold_{fold['fold']}"]
        keys = pd.DataFrame(context["endpoints"])[["engine_id", "cycle"]]
        assert sorted(keys["engine_id"].tolist()) == fold["check_ids"]
        assert keys["cycle"].min() >= 30
        assert not keys["engine_id"].duplicated().any()
        assert context["dataset_partition"] == "train"
        assert context["count"] == context["common_30_cycle_count"] == len(fold["check_ids"])
        records = [
            {**row, "eligible_30_cycle_window": True}
            for row in keys.astype(int).to_dict(orient="records")
        ]
        assert f.canonical_sha256(records) == context["endpoints_sha256"]
        assert f.canonical_sha256(keys.astype(int).to_dict(orient="records")) == context["common_30_cycle_keys_sha256"]
        fit = history.loc[history["engine_id"].isin(fold["fit_ids"])]
        fit_keys = fit.loc[fit["cycle"] >= 30, ["engine_id", "cycle"]].astype(int)
        fit_keys = fit_keys.sort_values(["engine_id", "cycle"])
        assert context["common_training_window_rows"] == len(fit_keys)
        assert f.canonical_sha256(fit_keys.to_dict(orient="records")) == context["common_training_window_keys_sha256"]
    assert sorted(seen) == list(range(1, 101))
    official = endpoints["contexts"]["official_test"]
    assert official["dataset_partition"] == "test"
    assert official["count"] == official["common_30_cycle_count"] == 100
    official_keys = pd.DataFrame(official["endpoints"])
    assert (official_keys["cycle"] >= 38).all()
    # Labels, sensors and future-cycle values never determine frozen splits/endpoints.
    changed = history.copy()
    changed[["rul", "final_cycle", "sensor_2"]] = -1e9
    assert f.freeze_splits_and_endpoints(changed, changed) == (splits, endpoints)


def test_frozen_artifacts_checksums_provenance_and_fd003_feature_difference():
    checksums = json.loads((FROZEN / "checksums.json").read_text())
    anchor = hashlib.sha256((FROZEN / "checksums.json").read_bytes()).hexdigest()
    frozen = f.load_frozen(anchor)
    for name, expected in checksums["files"].items():
        assert hashlib.sha256((FROZEN / name).read_text(encoding="ascii").encode("ascii")).hexdigest() == expected
    dataset = frozen["dataset.json"]
    for filename, spec in f.EXPECTED_FILES.items():
        for key, value in spec.items():
            assert dataset["files"][filename][key] == value
    assert dataset["source_artifact"]["sha256"] == f.ARCHIVE_SHA256
    assert "FD001" in dataset["feature_protocol"]["fd001_difference"]
    assert "sensor_10" in dataset["feature_protocol"]["fd001_difference"]
    assert dataset["target"]["cap"] is None
    provenance = dataset["provenance"]
    for name, expected in provenance["source_sha256"].items():
        assert not Path(name).is_absolute()
        assert f.text_hash(ROOT / name) == expected
    for artifact in FROZEN.glob("*.json"):
        text = artifact.read_text()
        assert "C:\\" not in text and "C:/" not in text
        if artifact.name != "dataset.json":
            assert "CMAPSSData.zip" not in text
    assert dataset["source_artifact"]["label"] == "CMAPSSData.zip"
    endpoints = frozen["endpoints.json"]
    assert [endpoints["contexts"][f"cv_fold_{i}"]["count"] for i in (1, 2, 3)] == [34, 33, 33]
    assert endpoints["contexts"]["official_test"]["count"] == 100
    # Tampered frozen metadata or checksum anchor fails closed.
    tampered = ROOT / "tmp-not-created"
    assert not tampered.exists()
    with pytest.raises(ValueError):
        f.load_frozen("0" * 64)
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory)
        for artifact in FROZEN.glob("*.json"):
            (target / artifact.name).write_bytes(artifact.read_bytes())
        data = json.loads((target / "dataset.json").read_text())
        data["dataset"] = "tampered"
        (target / "dataset.json").write_text(json.dumps(data))
        with pytest.raises(ValueError):
            f.load_frozen(anchor, frozen_dir=target)


def test_fit_fold_feature_selection_differs_from_fd001_and_ignores_check_data():
    history = small_history()
    fit = history.loc[history["engine_id"] <= 4]
    spec = f.select_feature_spec(fit)
    assert spec["selection"] == "fit_fold_nonconstant_v1"
    assert spec["channels"] == [
        "cycle", "setting_1", "setting_2",
        *[f"sensor_{i}" for i in range(1, 16)],
        "sensor_17", "sensor_20", "sensor_21",
    ]
    assert spec["dropped_channels"] == ["setting_3", "sensor_16", "sensor_18", "sensor_19"]
    assert {"sensor_1", "sensor_5", "sensor_10"} <= set(spec["channels"])
    assert set(FD001_SENSORS) != set(spec["sensors"])
    assert not set(CONSTANT_SENSORS) & set(spec["sensors"])
    assert len(spec["channels"]) == 21 and len(spec["rf_features"]) == 57
    assert spec["rf_features"][:21] == spec["channels"]
    assert spec["rf_features"][21:] == (
        [f"{s}_mean_5" for s in spec["sensors"]]
        + [f"{s}_std_5" for s in spec["sensors"]]
    )
    # Labels and check-fold values do not affect the fit-fold selection.
    fit_labeled = fit.copy()
    fit_labeled[["rul", "final_cycle"]] = 1e20
    assert f.select_feature_spec(fit_labeled) == spec
    # Fold-local selection genuinely drops channels constant in the supplied fit fold.
    fold_with_constant_sensor10 = fit.copy()
    fold_with_constant_sensor10["sensor_10"] = 7.0
    changed = f.select_feature_spec(fold_with_constant_sensor10)
    assert "sensor_10" in changed["dropped_channels"]
    assert "sensor_10" not in changed["channels"]
    # prepare_fold selects from fit only; changing check-fold sensor/file data cannot
    # change selected channels or the training representation.
    frozen, splits, endpoints = frozen_for(history)
    membership, context = splits["folds"][0], endpoints["contexts"]["cv_fold_1"]
    arrays, targets, identity = f.prepare_fold(history, membership, context)
    assert identity["channels"] == spec["channels"]
    assert identity["feature_selection"] == "fit_fold_nonconstant_v1"
    modified = history.copy()
    modified.loc[modified["engine_id"].isin(membership["check_ids"]), ["sensor_10", "sensor_16", "setting_1"]] = 5.0
    arrays2, targets2, identity2 = f.prepare_fold(modified, membership, context)
    assert identity2 == identity
    for name in ("train_x", "train_y", "inner_indices", "stop_x", "stop_y", "rf_x"):
        np.testing.assert_array_equal(arrays[name], arrays2[name])
    np.testing.assert_array_equal(targets, targets2)
    # The changed outer check data itself is still reflected in its evaluation inputs.
    assert not np.array_equal(arrays["eval_x"], arrays2["eval_x"])


def test_causal_windows_tabular_features_reset_per_engine_and_exclude_future():
    history = synthetic_history({1: 36, 2: 36})
    fit = history.loc[history["engine_id"] == 1]
    spec = f.select_feature_spec(fit)
    channels = spec["channels"]
    windows, ends = f.build_selected_windows(history, channels, 30)
    assert windows.shape == (14, 30, len(channels))
    keys = history.loc[ends, ["engine_id", "cycle"]]
    assert keys.to_records(index=False).tolist() == (
        [(1, c) for c in range(30, 37)] + [(2, c) for c in range(30, 37)]
    )
    cycle_pos = channels.index("cycle")
    assert windows[0, :, cycle_pos].tolist() == list(range(1, 31))
    assert windows[7, :, cycle_pos].tolist() == list(range(1, 31))
    sensor_pos = channels.index("sensor_2")
    assert windows[7, 0, sensor_pos] == pytest.approx(2 * 1.7 + 1 * 0.3 + 0.02)
    tabular = f.build_selected_tabular(history, spec)
    assert tabular.columns.tolist() == spec["rf_features"] and tabular.shape == (72, 57)
    assert not tabular.isna().any().any()
    assert tabular.loc[0, "sensor_2_mean_5"] == pytest.approx(history.loc[0, "sensor_2"])
    assert tabular.loc[0, "sensor_2_std_5"] == 0.0
    assert tabular.loc[36, "sensor_2_mean_5"] == pytest.approx(history.loc[36, "sensor_2"])
    assert tabular.loc[36, "sensor_2_std_5"] == 0.0
    # Future cycles, other engines and labels never change earlier features/windows.
    changed = history.copy()
    value_channels = [column for column in f.CANDIDATE_CHANNELS if column != "cycle"]
    changed.loc[(changed["engine_id"] == 1) & (changed["cycle"] > 32), value_channels] = -1e9
    changed.loc[changed["engine_id"] == 2, value_channels] = 1e9
    changed[["rul", "final_cycle"]] = -1e12
    windows2, ends2 = f.build_selected_windows(changed, channels, 30)
    keys2 = changed.loc[ends2, ["engine_id", "cycle"]]
    mask_original = (keys["engine_id"] == 1) & (keys["cycle"] <= 32)
    mask_same = [i for i, k in enumerate(keys2.to_records(index=False).tolist()) if k in set(keys[mask_original].to_records(index=False).tolist())]
    original_indices = [i for i, keep in enumerate(mask_original) if keep]
    np.testing.assert_array_equal(windows[original_indices], windows2[mask_same])
    tab2 = f.build_selected_tabular(changed, spec)
    pd.testing.assert_frame_equal(tabular.loc[0:31], tab2.loc[0:31])
    # Windows ignore label/future columns entirely.
    changed_future = history.copy()
    changed_future.loc[changed_future["cycle"] > 30, "sensor_2"] = 1e15
    windows3, _ = f.build_selected_windows(changed_future, channels, 30)
    np.testing.assert_array_equal(windows[0], windows3[0])


def test_prepare_fold_matches_cycle30_endpoints_and_rejects_leakage():
    history = small_history()
    frozen, splits, endpoints = frozen_for(history)
    for fold in splits["folds"]:
        membership = fold
        context = endpoints["contexts"][f"cv_fold_{fold['fold']}"]
        arrays, targets, identity = f.prepare_fold(history, membership, context)
        fit = history.loc[history["engine_id"].isin(membership["fit_ids"])]
        check = history.loc[history["engine_id"].isin(membership["check_ids"])]
        keys = pd.DataFrame(context["endpoints"]).sort_values("engine_id").reset_index(drop=True)
        channels = identity["channels"]
        n = sum(int(length) - 29 for length in fit.groupby("engine_id").size())
        assert arrays["train_x"].shape == (n, 30, len(channels))
        assert identity["fit_rows"] == n
        assert arrays["rf_x"].shape == (n, len(identity["rf_features"]))
        assert arrays["eval_x"].shape == (len(keys), 30, len(channels))
        assert arrays["rf_eval_x"].shape == (len(keys), len(identity["rf_features"]))
        assert targets.shape == (len(keys),)
        assert identity["sample_count"] == len(keys)
        assert identity["check_engine_ids"] == sorted(membership["check_ids"])
        expected_targets = check.groupby("engine_id")["cycle"].max().loc[keys["engine_id"]].to_numpy() - keys["cycle"].to_numpy()
        np.testing.assert_array_equal(targets, expected_targets.astype(float))
        assert identity["channels"] == channels
        # Reconstruct training row keys/order independently from the fit fold only.
        fit_x, fit_ends = f.build_selected_windows(fit, channels, 30)
        np.testing.assert_array_equal(arrays["train_x"], fit_x)
        fit_keys = fit.loc[fit_ends, ["engine_id", "cycle"]].astype(int).reset_index(drop=True)
        train_cycles = arrays["train_x"][:, -1, channels.index("cycle")]
        assert (train_cycles >= 30).all()
        np.testing.assert_array_equal(train_cycles, fit_keys["cycle"].to_numpy(dtype=np.float32))
        fit_final = fit.groupby("engine_id")["cycle"].max()
        train_targets = (
            fit_keys["engine_id"].map(fit_final).to_numpy() - fit_keys["cycle"].to_numpy()
        ).astype(np.float32)
        np.testing.assert_array_equal(arrays["train_y"], train_targets)
        spec = f.select_feature_spec(fit)
        assert spec["channels"] == channels and spec["rf_features"] == identity["rf_features"]
        rf_tab = f.build_selected_tabular(fit, spec)
        np.testing.assert_array_equal(arrays["rf_x"], rf_tab.loc[fit_ends].to_numpy(np.float32))
        np.testing.assert_array_equal(
            arrays["rf_x"][:, :len(channels)],
            fit.loc[fit_ends, channels].to_numpy(np.float32),
        )
        # Outer evaluation rows use exactly the frozen check engine/cycle endpoints.
        np.testing.assert_array_equal(
            arrays["eval_x"][:, -1, channels.index("cycle")],
            keys["cycle"].to_numpy(dtype=np.float32),
        )
        terminal = check.set_index(["engine_id", "cycle"], drop=False).loc[
            list(keys[["engine_id", "cycle"]].itertuples(index=False, name=None)), channels
        ].to_numpy(np.float32)
        np.testing.assert_array_equal(arrays["eval_x"][:, -1, :], terminal)
        np.testing.assert_array_equal(arrays["rf_eval_x"][:, :len(channels)], terminal)
        # Inner stopping engines/endpoints are engine-disjoint from outer check engines.
        inner = f.inner_membership(membership)
        assert set(inner["training_ids"]).isdisjoint(inner["stopping_ids"])
        assert set(inner["training_ids"]) | set(inner["stopping_ids"]) == set(membership["fit_ids"])
        assert set(inner["stopping_ids"]).isdisjoint(membership["check_ids"])
        assert len(arrays["stop_x"]) == len(inner["stopping_ids"]) <= 20
        assert identity["inner_training_rows"] == len(arrays["inner_indices"])
        expected_inner = np.flatnonzero(fit_keys["engine_id"].isin(inner["training_ids"]).to_numpy())
        np.testing.assert_array_equal(arrays["inner_indices"], expected_inner)
        fit_inner_ids = set(fit_keys.loc[arrays["inner_indices"], "engine_id"].tolist())
        assert fit_inner_ids == set(inner["training_ids"])
        stopping = fit.loc[fit["engine_id"].isin(inner["stopping_ids"])]
        stop_keys = select_observation_rows(
            stopping, seed=42 + fold["fold"], minimum_cycle=30
        )[["engine_id", "cycle"]].astype(int).sort_values(["engine_id", "cycle"]).reset_index(drop=True)
        lookup = {
            (int(engine), int(cycle)): index
            for index, (engine, cycle) in enumerate(fit_keys.itertuples(index=False, name=None))
        }
        stop_positions = np.asarray(
            [lookup[(int(engine), int(cycle))] for engine, cycle in stop_keys.itertuples(index=False, name=None)],
            dtype=np.int64,
        )
        assert sorted(fit_keys.loc[stop_positions, "engine_id"].tolist()) == sorted(inner["stopping_ids"])
        np.testing.assert_array_equal(arrays["stop_x"], fit_x[stop_positions])
        np.testing.assert_array_equal(arrays["stop_y"], train_targets[stop_positions])
        assert f.prepare_fold(history, membership, context, expected_inner=inner)[2] == identity
    # Leakage/tamper and eligibility failures are fail-closed.
    membership, context = splits["folds"][0], endpoints["contexts"]["cv_fold_1"]
    overlap = dict(membership, check_ids=sorted(membership["check_ids"] + membership["fit_ids"][:1]))
    with pytest.raises(ValueError):
        f.prepare_fold(history, overlap, context)
    with pytest.raises(ValueError):
        f.prepare_fold(history, membership, {**context, "dataset_partition": "test"})
    broken = dict(context, endpoints_sha256="0" * 64)
    with pytest.raises(ValueError):
        f.prepare_fold(history, membership, broken)
    wrong_rows = dict(context, common_training_window_rows=context["common_training_window_rows"] + 1)
    with pytest.raises(ValueError):
        f.prepare_fold(history, membership, wrong_rows)
    with pytest.raises(ValueError):
        f.prepare_fold(history, membership, context, expected_inner={"training_ids": [], "stopping_ids": []})
    # Endpoint before a complete 30-cycle window rejected even with matching hashes.
    short_context = dict(context)
    endpoints_short = [dict(row, cycle=29) for row in context["endpoints"]]
    short_context.update(
        endpoints=endpoints_short,
        endpoints_sha256=f.canonical_sha256(endpoints_short),
        common_30_cycle_keys_sha256=f.canonical_sha256([{"engine_id": r["engine_id"], "cycle": r["cycle"]} for r in endpoints_short]),
    )
    with pytest.raises(ValueError):
        f.prepare_fold(history, membership, short_context)


def test_verify_fd003_reads_directory_and_zip_read_only_and_fails_closed(tmp_path):
    train = synthetic_history({engine: 32 + engine % 5 for engine in range(1, 7)})
    test = synthetic_history({engine: 31 + engine % 4 for engine in range(1, 7)})
    rul = b"10\n20\n30\n40\n50\n60\n"
    train_data, test_data = raw_bytes(train), raw_bytes(test)
    specs = expected_files_for(train_data, test_data, rul)
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "train_FD003.txt").write_bytes(train_data)
    (directory / "test_FD003.txt").write_bytes(test_data)
    (directory / "RUL_FD003.txt").write_bytes(rul)
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    manifest, train_frame, test_frame = f.verify_fd003(directory, expected_files=specs, archive_sha256="0" * 64)
    assert manifest["dataset"] == "NASA C-MAPSS FD003"
    assert train_frame.shape == (len(train), 26) and test_frame.shape == (len(test), 26)
    assert manifest["files"]["train_FD003.txt"]["sha256"] == specs["train_FD003.txt"]["sha256"]
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before
    # Zip member reading is read-only and verifies archive + member hashes.
    archive = tmp_path / "synthetic-CMAPSSData.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name in ("train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt"):
            bundle.write(directory / name, arcname=name)
    zip_bytes = archive.read_bytes()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    manifest2, _, _ = f.verify_fd003(archive, expected_files=specs, archive_sha256=zip_sha)
    assert manifest2["files"]["test_FD003.txt"]["sha256"] == specs["test_FD003.txt"]["sha256"]
    assert archive.read_bytes() == zip_bytes
    with pytest.raises(ValueError, match="archive checksum mismatch"):
        f.verify_fd003(archive, expected_files=specs, archive_sha256="0" * 64)
    # Tampered member fails closed and is never modified.
    tampered = directory / "train_FD003.txt"
    tampered.write_bytes(tampered.read_bytes() + b"0\n")
    tampered_bytes = tampered.read_bytes()
    with pytest.raises(ValueError, match="checksum mismatch"):
        f.verify_fd003(directory, expected_files=specs)
    assert tampered.read_bytes() == tampered_bytes
    # Training protocol opens train only (test/RUL can be absent) and replays folds.
    directory2 = tmp_path / "train-only"
    directory2.mkdir()
    train2 = synthetic_history({engine: 34 for engine in range(1, 7)})
    train2_data = raw_bytes(train2)
    specs2 = expected_files_for(train2_data, test_data, rul)
    (directory2 / "train_FD003.txt").write_bytes(train2_data)
    splits, endpoints = f.freeze_splits_and_endpoints(train2, train2)
    frozen = {
        "dataset.json": {
            "files": {"train_FD003.txt": {"sha256": specs2["train_FD003.txt"]["sha256"]}},
            "target": {"cap": None, "units": "operating cycles",
                       "training": "engine final recorded cycle minus observed cycle"},
        },
        "splits.json": splits,
        "endpoints.json": endpoints,
    }
    history, returned = f.load_training_protocol(directory2, frozen, expected_files=specs2)
    assert returned is frozen and len(history) == len(train2)
    assert f.verify_training_source_unchanged(directory2, frozen, expected_files=specs2) == specs2["train_FD003.txt"]["sha256"]
    (directory2 / "train_FD003.txt").write_bytes(train2_data + b"0\n")
    with pytest.raises(ValueError, match="hash mismatch|changed"):
        f.load_training_protocol(directory2, frozen, expected_files=specs2)
