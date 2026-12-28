"""Synthetic data and mocked predictive fitting only; never import native TF."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from reliabilityml import dl_runner as dl
from reliabilityml.features import BASE_FEATURES


def synthetic():
    rows = []
    for engine in range(1, 7):
        for cycle in range(1, 36+engine):
            row = {k: float(engine*10+cycle) for k in BASE_FEATURES}
            row.update(engine_id=engine, cycle=cycle, rul=-999, final_cycle=1e12)
            rows.append(row)
    history = pd.DataFrame(rows)
    membership = {"fold": 1, "fit_ids": [1, 2, 3, 4, 5], "check_ids": [6], "fit_rows": int((history.engine_id <= 5).sum())}
    fit_keys = history.loc[(history.engine_id <= 5) & (history.cycle >= 30), ["engine_id", "cycle"]]
    keys = [{"engine_id": 6, "cycle": 31}]
    context = {"dataset_partition": "train", "endpoints": keys, "common_training_window_rows": len(fit_keys),
               "common_training_window_keys_sha256": dl.legacy.canonical_hash(fit_keys.to_dict(orient="records")),
               "common_30_cycle_count": 1, "common_30_cycle_keys_sha256": dl.legacy.canonical_hash(keys)}
    return history, membership, context


def payload():
    return dl.prepare_fold(*synthetic())


def test_default_and_library_calls_never_train_or_allocate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dispatch = Mock(); monkeypatch.setattr(dl, "run", dispatch)
    monkeypatch.setattr(dl, "preflight", lambda *args, **kwargs: {"training_executed": False, "execution_ready": False})
    assert dl.main([]) == 0
    assert json.loads(capsys.readouterr().out)["training_executed"] is False
    dispatch.assert_not_called()
    with pytest.raises(PermissionError): dl.worker(tmp_path)
    with pytest.raises(PermissionError): dl.train_neural({}, "lstm32", "pilot")
    with pytest.raises(SystemExit): dl.main(["--create-attempt"])
    assert list(tmp_path.iterdir()) == []


def test_import_does_not_load_numpy_pandas_or_tensorflow(tmp_path):
    code = "import sys; import reliabilityml.dl_runner; assert not {'numpy','pandas','tensorflow'} & set(sys.modules)"
    subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, check=True)


@pytest.mark.parametrize("field,value", [("threads", 8), ("maximum_epochs", 21), ("full_budget_seconds", 5000), ("window", 20)])
def test_config_tampering_rejected(tmp_path, monkeypatch, field, value):
    c = dl.load_config(); c[field] = value
    p = tmp_path / "config.json"; p.write_text(json.dumps(c)); monkeypatch.setattr(dl, "CONFIG", p)
    with pytest.raises(ValueError): dl.load_config()


def test_frozen_inner_ids_match_algorithm_without_dataset_access():
    frozen = dl.legacy._frozen()
    c = dl.load_config()
    for membership in frozen["splits.json"]["folds"]:
        inner = dl.inner_membership(membership)
        assert inner == c["inner_memberships"][str(membership["fold"])]
        assert set(inner["training_ids"]).isdisjoint(inner["stopping_ids"])
        assert set(inner["training_ids"] + inner["stopping_ids"]) == set(membership["fit_ids"])
        assert set(inner["stopping_ids"]).isdisjoint(membership["check_ids"])


def test_causal_windows_rf_matching_and_label_separation():
    history, membership, context = synthetic()
    arrays, targets, identity = dl.prepare_fold(history, membership, context)
    assert arrays["train_x"].shape == (45, 30, 18)
    assert arrays["rf_x"].shape == (45, 48) and targets.tolist() == [10]
    np.testing.assert_array_equal(arrays["train_x"][:, -1, 0], arrays["rf_x"][:, 0])
    assert arrays["eval_x"].shape == (1, 30, 18) and arrays["eval_x"][0, :, 0].tolist() == list(range(2, 32))
    altered = history.copy(); altered[['rul', 'final_cycle']] = 1e20
    altered.loc[(altered.engine_id == 6) & (altered.cycle > 31), 'sensor_2'] = 1e15
    again = dl.prepare_fold(altered, membership, context)
    for name in arrays: np.testing.assert_array_equal(arrays[name], again[0][name])
    assert identity == again[2]
    assert 'eval_y' not in dl.selected_arrays(arrays, 'lstm32', 'full')
    assert 'eval_x' not in dl.selected_arrays(arrays, 'lstm32', 'pilot')
    assert not {'rul', 'final_cycle'} & set(BASE_FEATURES)


@pytest.mark.parametrize("kind", ["overlap", "official", "common_keys", "endpoint", "cycles"])
def test_leakage_and_eligibility_mismatches_fail_closed(kind):
    h, m, c = synthetic()
    if kind == "overlap": m['check_ids'] = [1]
    elif kind == "official": c['dataset_partition'] = 'test'
    elif kind == "common_keys": c['common_training_window_keys_sha256'] = 'bad'
    elif kind == "endpoint": c['endpoints'][0]['cycle'] = 1
    else: h.loc[(h.engine_id == 1) & (h.cycle == 4), 'cycle'] = 3
    with pytest.raises((ValueError, KeyError)): dl.prepare_fold(h, m, c)


@pytest.mark.parametrize("kind", ['lstm32', 'gru32'])
def test_architecture_and_train_only_normalization_with_fake_tf(kind):
    arrays, _, _ = payload(); x = arrays['train_x'][:2]
    tf = Mock(); normalizer = Mock(); tf.keras.layers.Normalization.return_value = normalizer
    dl.make_model(tf, kind, x)
    cell = tf.keras.layers.LSTM if kind == 'lstm32' else tf.keras.layers.GRU
    cell.assert_called_once_with(32, dropout=0., recurrent_dropout=0.)
    np.testing.assert_array_equal(normalizer.adapt.call_args.args[0], x.reshape(-1, 18))
    tf.keras.layers.Dense.assert_any_call(16, activation='relu'); tf.keras.layers.Dense.assert_any_call(1)
    tf.keras.optimizers.Adam.assert_called_once_with(learning_rate=.001)
    tf.keras.Sequential.return_value.compile.assert_called_once_with(optimizer=tf.keras.optimizers.Adam.return_value, loss='mae')


def mocked_tf(monkeypatch, losses):
    monkeypatch.setattr(dl, 'training_resource_check', Mock(return_value={'execution_ready': True}))
    first, final = Mock(), Mock()
    first.fit.return_value = SimpleNamespace(history={'val_loss': losses, 'loss': [1.]*len(losses)})
    final.fit.return_value = SimpleNamespace(history={'loss': [1., 1., 1.]})
    final.predict.return_value = np.array([[2.]], dtype=np.float32)
    factory = Mock(side_effect=[first, final]); monkeypatch.setattr(dl, 'make_model', factory)
    return first, final, factory, SimpleNamespace(keras=SimpleNamespace(callbacks=SimpleNamespace(EarlyStopping=Mock())))


def test_inner_stopping_then_fresh_outer_refit_only_with_mocks(monkeypatch):
    arrays, _, _ = payload()
    first, final, factory, tf = mocked_tf(monkeypatch, [8., 7.95, 7.7, 7.8])
    result, predictions = dl.train_neural(arrays, 'lstm32', 'full', execute_authorized=True, tf_module=tf)
    assert result['best_epoch'] == 3 and result['refit_epochs'] == 3 and result['refit_performed']
    np.testing.assert_array_equal(factory.call_args_list[0].args[2], arrays['train_x'][arrays['inner_indices']])
    np.testing.assert_array_equal(factory.call_args_list[1].args[2], arrays['train_x'])
    assert first.fit.call_args.kwargs['epochs'] == 20 and first.fit.call_args.kwargs['batch_size'] == 256
    assert final.fit.call_args.kwargs['epochs'] == 3 and 'validation_data' not in final.fit.call_args.kwargs
    np.testing.assert_array_equal(first.fit.call_args.kwargs['validation_data'][0], arrays['stop_x'])
    assert predictions.tolist() == [2.]
    assert dl.training_resource_check.call_count == 2


def test_pilot_does_not_refit_or_predict_outer_endpoints(monkeypatch):
    arrays, _, _ = payload(); arrays = dl.selected_arrays(arrays, 'gru32', 'pilot')
    first, final, factory, tf = mocked_tf(monkeypatch, [9., 8.])
    result, predictions = dl.train_neural(arrays, 'gru32', 'pilot', execute_authorized=True, tf_module=tf)
    assert first.fit.call_args.kwargs['epochs'] == 5 and factory.call_count == 1
    assert predictions is None and not result['refit_performed']
    first.predict.assert_not_called(); final.fit.assert_not_called()
    assert dl.training_resource_check.call_count == 1


def test_fresh_resource_failure_prevents_normalizer_or_model_fitting(monkeypatch):
    arrays, _, _ = payload()
    monkeypatch.setattr(dl.legacy, 'preflight', lambda c: {'execution_ready':False})
    factory=Mock();monkeypatch.setattr(dl,'make_model',factory)
    with pytest.raises(RuntimeError,match='resource gate'):
        dl.train_neural(arrays,'lstm32','pilot',execute_authorized=True,tf_module=Mock())
    factory.assert_not_called()


def test_nonfinite_inner_loss_prevents_refit(monkeypatch):
    arrays, _, _ = payload(); _, final, _, tf = mocked_tf(monkeypatch, [1., float('nan')])
    with pytest.raises(ValueError): dl.train_neural(arrays, 'lstm32', 'full', execute_authorized=True, tf_module=tf)
    final.fit.assert_not_called()


def test_nonfinite_refit_loss_prevents_predictions(monkeypatch):
    arrays, _, _ = payload(); _, final, _, tf = mocked_tf(monkeypatch, [8.,7.95,7.7])
    final.fit.return_value = SimpleNamespace(history={'loss':[1.,float('nan'),1.]})
    with pytest.raises(ValueError,match='refit'):dl.train_neural(arrays,'gru32','full',execute_authorized=True,tf_module=tf)
    final.predict.assert_not_called()


def test_unknown_phase_rejected_before_framework_or_normalizer():
    tf=Mock()
    with pytest.raises(ValueError):dl.train_neural({},'lstm32','unknown',execute_authorized=True,tf_module=tf)
    with pytest.raises(ValueError):dl.make_model(tf,'unapproved',np.zeros((1,30,18),np.float32))
    tf.keras.layers.Normalization.assert_not_called()


@pytest.mark.parametrize('case,phase', [('lstm32','pilot'), ('gru32','full'), ('rf48-matched','full')])
def test_cross_runtime_transfer_numeric_roundtrip(tmp_path, case, phase):
    arrays, _, identity = payload(); binding = {'phase':phase,'synthetic':True}
    selected = dl.selected_arrays(arrays, case, phase)
    digest = dl.write_transfer(tmp_path, selected, binding, case, 1, identity)
    manifest, read = dl.read_transfer(tmp_path, digest, binding, dl.case_key(case, 1))
    assert manifest['identity'] == identity
    for name in selected: np.testing.assert_array_equal(read[name], selected[name])
    assert not {'eval_y', 'targets'} & set(read)


@pytest.mark.parametrize('kind', ['hash','path','shape','dtype','outer_labels','nonfinite'])
def test_transfer_tampering_and_injected_outer_labels_rejected(tmp_path, kind):
    arrays, _, identity = payload(); binding={'phase':'full'}
    selected=dl.selected_arrays(arrays,'lstm32','full')
    digest=dl.write_transfer(tmp_path,selected,binding,'lstm32',1,identity)
    p=tmp_path/'transfer.json'; manifest=json.loads(p.read_text())
    if kind=='hash': (tmp_path/'train_y.npy').write_bytes(b'corrupt')
    elif kind=='path': manifest['arrays']['../escape']=manifest['arrays'].pop('train_y')
    elif kind=='shape': manifest['arrays']['train_y']['shape']=[1]
    elif kind=='dtype': manifest['arrays']['train_y']['dtype']='object'
    elif kind=='outer_labels': manifest['arrays']['eval_y']=manifest['arrays']['train_y']
    else:
        x=selected['train_y'].copy(); x[0]=np.nan; np.save(tmp_path/'train_y.npy',x)
        manifest['arrays']['train_y']['sha256']=dl.legacy.byte_hash(tmp_path/'train_y.npy')
    if kind!='hash': p.write_text(json.dumps(manifest)); digest=dl.legacy.byte_hash(p)
    with pytest.raises(ValueError): dl.read_transfer(tmp_path,digest,binding,'lstm32-f1')


def test_huge_npy_header_rejected_before_allocation(tmp_path, monkeypatch):
    arrays, _, identity=payload(); binding={'phase':'full'}
    dl.write_transfer(tmp_path,dl.selected_arrays(arrays,'lstm32','full'),binding,'lstm32',1,identity)
    array_path=tmp_path/'train_x.npy'
    with array_path.open('wb') as stream:
        np.lib.format.write_array_header_1_0(stream,{'descr':'<f4','fortran_order':False,'shape':(2**31,30,18)})
    p=tmp_path/'transfer.json'; manifest=json.loads(p.read_text()); info=manifest['arrays']['train_x']
    info.update(shape=[2**31,30,18],sha256=dl.legacy.byte_hash(array_path)); p.write_text(json.dumps(manifest))
    loader=Mock(); monkeypatch.setattr(np,'load',loader)
    with pytest.raises(ValueError): dl.read_transfer(tmp_path,dl.legacy.byte_hash(p),binding,'lstm32-f1')
    loader.assert_not_called()


def test_metadata_probe_no_tf_import_and_wrong_profile_rejected(tmp_path, monkeypatch):
    expected=dl.load_config()['tensorflow_runtime']
    call=Mock(return_value=SimpleNamespace(stdout=json.dumps({'runtime':expected,'cpu_build':True})))
    monkeypatch.setattr(dl.subprocess,'run',call)
    assert dl.inspect_tf_runtime(tmp_path/'python.exe')['cpu_build']
    command=call.call_args.args[0]
    assert '-I' in command and 'import tensorflow' not in command[-1]
    call.return_value.stdout=json.dumps({'runtime':{**expected,'pandas':'3.0.6'},'cpu_build':True})
    with pytest.raises(ValueError): dl.inspect_tf_runtime(tmp_path/'python.exe')


def test_missing_worker_environment_preflight_cannot_allocate(tmp_path, monkeypatch):
    monkeypatch.setattr(dl,'ROOT',tmp_path)
    monkeypatch.setattr(dl.legacy,'preflight',lambda c:{'execution_ready':True,'stop_reasons':[]})
    monkeypatch.setattr(dl,'tf_interpreter',Mock(side_effect=RuntimeError('missing')))
    result=dl.preflight()
    assert not result['execution_ready'] and result['training_executed'] is False
    assert not (tmp_path/'evidence').exists()


@pytest.mark.isolated_runtime
def test_actual_tensorflow_environment_reads_synthetic_arrays_without_tf_or_pandas(tmp_path):
    arrays, _, identity = payload();binding={'phase':'full'}
    digest=dl.write_transfer(tmp_path,dl.selected_arrays(arrays,'gru32','full'),binding,'gru32',1,identity)
    code="""import json,pathlib,sys
from reliabilityml import dl_runner as d
m,a=d.read_transfer(pathlib.Path(sys.argv[1]),sys.argv[2],{'phase':'full'},'gru32-f1')
assert 'tensorflow' not in sys.modules and 'pandas' not in sys.modules
print(json.dumps({'shape':list(a['train_x'].shape),'dtype':str(a['train_x'].dtype)}))
"""
    result=subprocess.run([str(dl.tf_interpreter()),'-B','-c',code,str(tmp_path),digest],capture_output=True,text=True,timeout=30,check=True)
    assert json.loads(result.stdout)=={'shape':[45,30,18],'dtype':'float32'}


def test_static_integrity_rejects_changed_source_without_worker_import(tmp_path,monkeypatch):
    monkeypatch.setattr(dl,'ROOT',tmp_path)
    p=tmp_path/'source.py';p.write_text('original')
    binding={'config_sha256':dl.legacy.byte_hash(dl.CONFIG),'source_sha256':{'source.py':'0'*64}}
    with pytest.raises(ValueError,match='Source changed'):dl.static_integrity(binding)


def test_transfer_size_limits_enforced_before_loading(tmp_path,monkeypatch):
    arrays,_,identity=payload();binding={'phase':'full'}
    digest=dl.write_transfer(tmp_path,dl.selected_arrays(arrays,'lstm32','full'),binding,'lstm32',1,identity)
    config=dl.load_config();config['maximum_array_bytes']=10
    monkeypatch.setattr(dl,'load_config',lambda:config)
    loader=Mock();monkeypatch.setattr(np,'load',loader)
    with pytest.raises(ValueError):dl.read_transfer(tmp_path,digest,binding,'lstm32-f1')
    loader.assert_not_called()


@pytest.mark.parametrize('kind',['indices','shape','negative_target','extra_target'])
def test_numeric_schema_rejects_malformed_payload_before_writing(tmp_path,kind):
    arrays,_,identity=payload();arrays=dl.selected_arrays(arrays,'lstm32','full')
    if kind=='indices':arrays['inner_indices'][0]=999999
    elif kind=='shape':arrays['eval_x']=arrays['eval_x'][:,:,:1]
    elif kind=='negative_target':arrays['train_y'][0]=-1
    else:arrays['eval_y']=np.ones(1,np.float32)
    with pytest.raises(ValueError):dl.write_transfer(tmp_path,arrays,{'phase':'full'},'lstm32',1,identity)
    assert list(tmp_path.iterdir())==[]
