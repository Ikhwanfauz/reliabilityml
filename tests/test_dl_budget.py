"""No real datasets, TensorFlow operations, RF fits or actual evidence claims."""
import copy
import json
import os
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from reliabilityml import dl_runner as dl
from test_ablation_budget import Clock, report
REAL_CASE_WORKER = dl.run_case_worker


def resource(cap=360):
    return {'timed_out':False,'exit_code':0,'active_processes_after_cleanup':0,
            'wall_seconds':1.,'timeout_seconds':cap,'allowed_logical_cpus':4,
            'cpu_thread_limit':4,'peak_job_commit_bytes':123456}


@pytest.fixture
def batch(tmp_path, monkeypatch):
    frozen=dl.legacy._frozen()
    monkeypatch.setattr(dl,'ROOT',tmp_path)
    raw=tmp_path/'raw'; raw.mkdir(); (raw/'train_FD001.txt').write_bytes(b'synthetic only')
    base={'protocol':'synthetic','dataset_sha256':dl.legacy.byte_hash(raw/'train_FD001.txt')}
    monkeypatch.setattr(dl,'tf_interpreter',lambda:Path(sys.executable))
    monkeypatch.setattr(dl,'base_binding',lambda _:copy.deepcopy(base))
    monkeypatch.setattr(dl,'preflight',lambda *a,**k:{'execution_ready':True})
    monkeypatch.setattr(dl,'static_integrity',lambda binding:None)
    monkeypatch.setattr(dl.legacy,'preflight',lambda c:{'execution_ready':True,'stop_reasons':[], 'available_ram_bytes':5*1024**3})
    monkeypatch.setattr(dl.shutil,'disk_usage',lambda _:type('Disk',(),{'free':10**10})())
    monkeypatch.setattr(dl.legacy,'load_training_protocol',lambda _: (None,frozen))
    history_folder=tmp_path/'evidence/m02-b-batch1-attempt-2';history_folder.mkdir(parents=True)
    historical=history_folder/'full-summary.json'; historical.write_text(json.dumps({'models':{'rf48':{'synthetic_context_only':True}}}))
    def prepare(history,membership,context):
        old=report('full','any',membership['fold'])
        identity={k:old[k] for k in ('training_keys_sha256','endpoint_keys_sha256','fit_rows','sample_count','check_engine_ids')}
        identity.update(inner_training_rows=50,inner_membership_sha256='inner-'+str(membership['fold']),inner_endpoint_keys_sha256='stop-'+str(membership['fold']))
        n=identity['sample_count']
        arrays={'train_x':np.zeros((70,30,18),np.float32),'train_y':np.ones(70,np.float32),
                'inner_indices':np.arange(50,dtype=np.int64),'stop_x':np.zeros((11,30,18),np.float32),
                'stop_y':np.ones(11,np.float32),'eval_x':np.zeros((n,30,18),np.float32),
                'rf_x':np.zeros((70,48),np.float32),'rf_eval_x':np.zeros((n,48),np.float32)}
        return arrays,np.ones(n,np.float64),identity
    monkeypatch.setattr(dl,'prepare_fold',prepare)
    def worker(arrays,identity,base,binding,case,fold,out,budget,interpreter,reviewed_pilot):
        cap=budget._allowed_cases()[dl.case_key(case,fold)]
        return {'status':'PASS','case':case,'fold':fold,'training':{'epochs_ran':5,'inner_fit_seconds':1.,'refit_performed':binding['phase']=='full'},'resources':resource(cap)}, (np.ones(identity['sample_count'],np.float32) if binding['phase']=='full' else None)
    work=Mock(side_effect=worker);monkeypatch.setattr(dl,'run_case_worker',work)
    return type('Batch',(),{'raw':raw,'base':base,'worker':work,'historical':historical})()


def pilot(batch):
    return dl.run(batch.raw,execute_authorized=True,create=True)


def full(batch,reviewed):
    return dl.run(batch.raw,'full',execute_authorized=True,create=True,reviewed_pilot=reviewed)


def test_matrix_limits_and_phase_isolation():
    assert sum(cap+5 for _,_,cap in dl.matrix('pilot'))==730
    assert sum(cap+5 for _,_,cap in dl.matrix('full'))==4005
    assert len(dl.matrix('full'))==9  # six neural inner/refit cases, three RF fits
    c=dl.load_config()
    assert c['pilot_budget_seconds']==900 and c['full_budget_seconds']==4500
    assert dl.paths('pilot')[2]==dl.paths('full')[2]==dl.legacy.attempt_paths()[2]


def test_library_default_no_fit_or_claim(batch):
    with pytest.raises(PermissionError):dl.run(batch.raw)
    assert not dl.paths('pilot')[1].exists()
    batch.worker.assert_not_called()


def test_mocked_complete_pilot_and_full_are_separate_and_comparable(batch, monkeypatch):
    before=batch.historical.read_bytes();summary=pilot(batch)
    assert summary['case_count']==2 and summary['ranking'] is None and summary['reserved_seconds']==730
    assert not dl.paths('full')[1].exists() and batch.worker.call_count==2
    reference=dl.finalized_pilot(batch.base)
    with pytest.raises(PermissionError):full(batch,None)
    with pytest.raises(PermissionError):full(batch,'bad')
    pilot_out=dl.paths('pilot')[0];files={p.name:p.read_bytes() for p in pilot_out.iterdir()}
    start=json.loads((pilot_out/'budget.json').read_text())['started']
    monkeypatch.setattr(dl.time,'time',lambda:start+86400)
    result=full(batch,reference['finalized_sha256'])
    assert batch.worker.call_count==11 and result['reserved_seconds']==4005
    assert set(result['models'])==set(dl.CASES)
    for model in result['models'].values():
        assert model['zero_clipped']['pooled']['count']==80 and model['zero_clipped']['pooled']['mae']==0
    assert files=={p.name:p.read_bytes() for p in pilot_out.iterdir()}
    assert batch.historical.read_bytes()==before
    with pytest.raises(FileExistsError):full(batch,reference['finalized_sha256'])


@pytest.mark.parametrize('kind',['corrupt_claim','missing_ledger','pending','binding','result','finalization'])
def test_corrupted_or_uncertain_pilot_blocks_full_without_new_budget(batch,kind):
    pilot(batch);out,claim,_=dl.paths('pilot')
    reviewed=dl.legacy.byte_hash(out/'finalized.json')
    if kind=='corrupt_claim':claim.write_text('{}')
    elif kind=='missing_ledger':(out/'budget.json').unlink()
    elif kind=='pending':(out/'budget.json.pending').write_text('partial')
    elif kind=='binding':
        p=out/'budget.json';value=json.loads(p.read_text());value['binding']['protocol']='other';p.write_text(json.dumps(value))
    elif kind=='result':(out/'lstm32-f1.json').write_text('{}')
    else:(out/'finalized.json').unlink()
    with pytest.raises((ValueError,RuntimeError,KeyError)):full(batch,reviewed)
    assert not dl.paths('full')[1].exists() and batch.worker.call_count==2
    with pytest.raises(FileExistsError):pilot(batch)


def test_global_lock_rejects_concurrent_execution(batch):
    with dl.legacy.ExecutionLock(dl.paths('pilot')[2]):
        with pytest.raises(OSError):pilot(batch)
    assert not dl.paths('pilot')[1].exists()
    batch.worker.assert_not_called()


def test_atomic_partial_creation_consumes_claim(batch,monkeypatch):
    monkeypatch.setattr(dl.legacy,'atomic_json',Mock(side_effect=OSError('synthetic crash')))
    binding={**batch.base,'phase':'pilot'}
    with dl.legacy.ExecutionLock(dl.paths('pilot')[2]) as shared:
        with pytest.raises(OSError):dl.create_phase(binding,shared)
        before=dl.paths('pilot')[1].read_bytes()
        with pytest.raises(FileExistsError):dl.create_phase(binding,shared)
        assert dl.paths('pilot')[1].read_bytes()==before


@pytest.mark.parametrize('status',['RUNNING','FAIL'])
def test_interrupted_or_failed_case_never_retries(batch,status):
    binding={**batch.base,'phase':'pilot'}
    with dl.legacy.ExecutionLock(dl.paths('pilot')[2]) as shared:
        out,bound=dl.create_phase(binding,shared)
        with dl.DLBudget(out,bound,execution_lock=shared,require_existing=True) as budget:
            budget.begin('lstm32-f1',360)
            if status=='FAIL':budget.finish('lstm32-f1','FAIL','a'*64)
    with pytest.raises(RuntimeError,match='interrupted'):dl.read_phase(binding)
    batch.worker.assert_not_called()


@pytest.mark.parametrize('phase,limit,case,cap',[('pilot',900,'lstm32-f1',360),('full',4500,'rf48-matched-f1',120)])
def test_absolute_budget_restart_and_nonrefundable_reservations(tmp_path,phase,limit,case,cap):
    clock=Clock();binding={'phase':phase}
    with dl.DLBudget(tmp_path,binding,clock=clock.wall,monotonic=clock.monotonic) as budget:
        assert budget.wall_remaining()==limit
        budget.begin(case,cap);budget.finish(case,'PASS','a'*64)
    clock.advance(10)
    with dl.DLBudget(tmp_path,binding,clock=clock.wall,monotonic=clock.monotonic) as budget:
        assert budget.wall_remaining()==limit-10 and budget.data['reserved_seconds']==cap+5
        with pytest.raises(ValueError):budget.begin(case,cap)
        clock.mono+=limit
        with pytest.raises(RuntimeError):budget.begin('gru32-f1',360 if phase=='pilot' else 600)


def test_expired_and_rollback_claims_block_restart(batch,monkeypatch):
    binding={**batch.base,'phase':'pilot'}
    with dl.legacy.ExecutionLock(dl.paths('pilot')[2]) as shared:
        out,_=dl.create_phase(binding,shared)
    started=json.loads((out/'budget.json').read_text())['started'];before=dl.paths('pilot')[1].read_bytes()
    for instant in (started-1,started+900):
        monkeypatch.setattr(dl.time,'time',lambda:instant)
        with pytest.raises(RuntimeError):dl.read_phase(binding)
    assert dl.paths('pilot')[1].read_bytes()==before


def test_bad_projection_blocks_full_before_claim(batch):
    pilot(batch);out=dl.paths('pilot')[0]
    # A resource projection can be rejected without changing any real ledger/evidence.
    reports=dl.finalized_pilot(batch.base)['reports']
    reports[0]['training']['inner_fit_seconds']=1000
    with pytest.raises(RuntimeError,match='projection'):dl.capacity_projection(reports)
    assert not dl.paths('full')[1].exists()


def test_preflight_failure_prevents_allocation(batch,monkeypatch):
    monkeypatch.setattr(dl,'preflight',lambda *a,**k:{'execution_ready':False})
    with pytest.raises(RuntimeError,match='no allocation'):pilot(batch)
    assert not dl.paths('pilot')[1].exists();batch.worker.assert_not_called()


def test_four_gib_ram_gate_uses_existing_hardware_rules(monkeypatch):
    monkeypatch.setattr(dl.legacy,'_hardware',lambda:{'available_logical_cpus':16,'available_ram_bytes':3*1024**3,'memory_load_percent':70,'cpu_busy_percent':5})
    result=dl.legacy.preflight(dl.load_config())
    assert not result['execution_ready'] and result['stop_reasons']


@pytest.mark.parametrize('failure',['runtime','receipt','gpu_environment','gpu_build','none'])
def test_worker_validates_receipt_runtime_and_cpu_only_before_mocked_training(batch,monkeypatch,failure):
    from reliabilityml import evaluation_supervisor as supervisor
    base={**batch.base,'tensorflow_interpreter_sha256':dl.legacy.byte_hash(sys.executable)}
    binding={**base,'phase':'pilot'}
    with dl.legacy.ExecutionLock(dl.paths('pilot')[2]) as shared:
        out,bound=dl.create_phase(binding,shared)
        with dl.DLBudget(out,bound,execution_lock=shared,require_existing=True) as budget:
            budget.begin('lstm32-f1',360)
            scratch=out/'scratch-synthetic';scratch.mkdir()
            m=dl.legacy._frozen()['splits.json']['folds'][0]
            arrays,_,identity=dl.prepare_fold(None,m,None)
            digest=dl.write_transfer(scratch,dl.selected_arrays(arrays,'lstm32','pilot'),bound,'lstm32',1,identity)
            budget.data['cases']['lstm32-f1']['transfer_sha256']=digest;budget.checkpoint()
            dl.legacy.atomic_json(scratch/'spec.json',{'base_binding':base,'phase':'pilot','key':'lstm32-f1','transfer_sha256':('bad' if failure=='receipt' else digest),'reviewed_pilot':None})
            monkeypatch.chdir(scratch)
            monkeypatch.setattr(dl,'runtime',lambda profile:({'bad':True} if failure=='runtime' else dl.load_config()[profile+'_runtime']))
            monkeypatch.setattr(supervisor,'process_affinity',lambda:15)
            import threadpoolctl
            monkeypatch.setattr(threadpoolctl,'threadpool_info',lambda:[{'internal_api':'synthetic','num_threads':4}])
            monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0' if failure=='gpu_environment' else '-1')
            tf=Mock();tf.sysconfig.get_build_info.return_value={'is_cuda_build':failure=='gpu_build'}
            tf.config.get_visible_devices.return_value=[]
            monkeypatch.setitem(sys.modules,'tensorflow',tf)
            train=Mock(return_value=({'epochs_ran':1},None));monkeypatch.setattr(dl,'train_neural',train)
            if failure=='none':
                result=dl.worker(scratch,execute_authorized=True)
                assert result['status']=='PASS';train.assert_called_once()
                tf.config.threading.set_intra_op_parallelism_threads.assert_called_once_with(4)
                tf.config.threading.set_inter_op_parallelism_threads.assert_called_once_with(1)
                tf.config.set_visible_devices.assert_called_once_with([],'GPU')
                assert not (scratch/'predictions.npy').exists()
            else:
                with pytest.raises((ValueError,RuntimeError)):dl.worker(scratch,execute_authorized=True)
                train.assert_not_called()


@pytest.mark.skipif(os.name!='nt',reason='Windows Job containment')
def test_synthetic_timeout_kills_descendants_and_removes_payload(batch,monkeypatch):
    from reliabilityml import evaluation_supervisor as supervisor
    original=supervisor.supervise;captured=[]
    child='import time; time.sleep(30)'
    code=f'import subprocess,sys,time;subprocess.Popen([sys.executable,"-B","-c",{child!r}]);time.sleep(30)'
    def safe(command,**kwargs):
        assert kwargs['environment']['CUDA_VISIBLE_DEVICES']=='-1' and kwargs['threads']==4
        kwargs['timeout']=1.5
        value=original([sys.executable,'-B','-c',code],**kwargs);captured.append(value);return value
    monkeypatch.setattr(supervisor,'supervise',safe)
    binding={**batch.base,'phase':'pilot'}
    with dl.legacy.ExecutionLock(dl.paths('pilot')[2]) as shared:
        out,bound=dl.create_phase(binding,shared)
        with dl.DLBudget(out,bound,execution_lock=shared,require_existing=True) as budget:
            budget.begin('lstm32-f1',360)
            frozen=dl.legacy._frozen();m=frozen['splits.json']['folds'][0]
            arrays,_,identity=dl.prepare_fold(None,m,None)
            with pytest.raises(RuntimeError,match='deadline/resource'):
                REAL_CASE_WORKER(arrays,identity,batch.base,bound,'lstm32',1,out,budget,Path(sys.executable))
        assert not list(out.glob('scratch-*'))
    assert captured[0]['active_processes_after_cleanup']==0 and captured[0]['total_job_processes']>=2
