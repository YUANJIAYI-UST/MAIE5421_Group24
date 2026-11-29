import copy
import json
from pathlib import Path

import pytest
from transparent_seg.protocol import validate_multiseed, validate_initialization, validate_frozen_protocol

ROOT = Path('configs/member4_multiseed_20261126')


@pytest.mark.parametrize('seed',[43,44])
@pytest.mark.parametrize('model',['A','C','D'])
def test_seed_protocol_matches_frozen_controls(seed,model):
    c=json.loads((ROOT/f'{model}_{seed}.json').read_text())
    p=json.loads(Path(c['frozen_protocol']).read_text())
    validate_multiseed(c,p)
    validate_initialization(c,p['initial_shared_state_sha256'])
    with pytest.raises(ValueError,match='initialization'):
        validate_initialization(c,'0'*64)


@pytest.mark.parametrize('change',[{'seed':42},{'seed':45},{'epochs':1},{'batch_size':4},
    {'augmentation':False},{'boundary_radius':1},{'max_steps_per_epoch':20},
    {'validation_interval':2},{'purpose':'pilot'},{'ablation':'B'}])
def test_repinning_d_cannot_change_training_controls(change):
    c=json.loads((ROOT/'D_43.json').read_text())
    p=json.loads(Path(c['frozen_protocol']).read_text())
    c.update(change)
    p['config']={k:v for k,v in c.items() if k not in ('frozen_protocol','frozen_protocol_sha256')}
    with pytest.raises(ValueError):validate_multiseed(c,p)


def test_seed_initializations_must_differ():
    c=json.loads((ROOT/'A_43.json').read_text())
    p=json.loads(Path(c['frozen_protocol']).read_text())
    p['initial_hashes']['44']=p['initial_hashes']['43']
    with pytest.raises(ValueError,match='initialization'):validate_multiseed(c,p)
