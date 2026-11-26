"""Exercise queued smoke/reload/formal ordering without a GPU or real trainer."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

DEPLOY=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("failure", ["none", "oom", "invalid_data"])
def test_full_pipeline_validates_before_formal_and_retries_only_memory(tmp_path, failure):
    root=tmp_path/"checkout";deploy=root/"local_deploy";deploy.mkdir(parents=True)
    shutil.copy2(DEPLOY/"train_position_full_pipeline.sh",deploy)
    recorder=deploy/"record.py"
    recorder.write_text("""import json,os,sys
from pathlib import Path
p=Path('calls.jsonl')
with p.open('a') as f:f.write(json.dumps(dict(stage=sys.argv[1:],exp=os.environ.get('EXP_NAME'),batch=os.environ.get('BATCH_SIZE'),acc=os.environ.get('GRADIENT_ACCUMULATION_STEPS'),steps=os.environ.get('STEPS')))+'\\n')
if '_smoke_mb2' in os.environ.get('EXP_NAME',''):
 failure=os.environ['TEST_FAILURE']
 if failure=='oom':print('RESOURCE_EXHAUSTED: GPU out of memory');sys.exit(1)
 if failure=='invalid_data':print('invalid dataset labels');sys.exit(2)
""")
    train=deploy/"train_position_full_server.sh"
    train.write_text('#!/usr/bin/env bash\nexec "$PI05_PYTHON" local_deploy/record.py train "$@"\n')
    (deploy/"check_position_policy_local.py").write_text(
        "exec(compile(open('local_deploy/record.py').read(),'record.py','exec'))\n")
    env={**os.environ,"PI05_PYTHON":sys.executable,"TEST_FAILURE":failure,
         "EXP_NAME":"full40k_test","STEPS":"40000","BATCH_SIZE":"2",
         "GRADIENT_ACCUMULATION_STEPS":"8","CUDA_VISIBLE_DEVICES":"GPU-test"}
    result=subprocess.run(["bash",str(deploy/"train_position_full_pipeline.sh")],env=env,
                          text=True,capture_output=True)
    calls=[json.loads(line)for line in(root/"calls.jsonl").open()]
    state=json.loads((root/"tmp/server_setup/full40k_test.pipeline.json").read_text())
    if failure=="invalid_data":
        assert result.returncode!=0
        assert state["phase"]=="smoke_failed"
        assert not any(x["exp"]=="full40k_test" and x["stage"]==["train"]for x in calls)
        return
    assert result.returncode==0,result.stderr
    assert state["phase"]=="completed"
    formal=next(x for x in calls if x["exp"]=="full40k_test" and x["stage"]==["train"])
    assert formal["steps"]=="40000"
    expected_batch="1" if failure=="oom" else "2"
    assert formal["batch"]==expected_batch
    assert int(formal["batch"])*int(formal["acc"])==16
    phases=[x["phase"]for x in state["history"]]
    assert phases.index("smoke_checkpoint_reload")<phases.index("formal_training")
    checks=[x for x in calls if x["stage"][0]!="train"]
    assert len(checks)==2
    assert "pi05_fr3_insert_joint_position_full_rtc" in checks[0]["stage"]
    assert any("/39999" in arg for arg in checks[1]["stage"])
