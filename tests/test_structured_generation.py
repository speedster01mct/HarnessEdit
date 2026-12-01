"""Check the migrated native generation path and its JSON response contract."""
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from harnessedit.serving.qwen3_vl import _generate, _parser, _structured_output_messages


def test_schema_instruction_remains_in_first_system_message():
    source = [{'role': 'system', 'content': 'distill'}, {'role': 'user', 'content': 'cases'}]
    result = _structured_output_messages(source, {'type': 'json_schema', 'json_schema': {'schema': {'type': 'object'}}})
    assert [message['role'] for message in result] == ['system', 'user']
    assert 'distill' in result[0]['content'] and 'JSON Schema' in result[0]['content']
    assert source[0]['content'] == 'distill'


def test_native_generation_receives_schema_prompt_and_checks_full_input_budget():
    class Inputs(dict):
        def to(self, device):
            return self
    processor = Mock()
    processor.apply_chat_template.return_value = Inputs(input_ids=np.array([[1, 2, 3]]))
    processor.batch_decode.return_value = ['{}']
    model = SimpleNamespace(device='cpu', config=SimpleNamespace(max_position_embeddings=16),
        generation_config=SimpleNamespace(eos_token_id=4), generate=Mock(return_value=np.array([[1, 2, 3, 4]])))
    payload = {'messages': [{'role': 'user', 'content': 'cases'}], 'max_tokens': 4,
               'response_format': {'type': 'json_schema', 'json_schema': {'schema': {'type': 'object'}}}}
    _generate(processor, model, SimpleNamespace(inference_mode=nullcontext), payload, _parser().parse_args([]))
    assert 'prefix_allowed_tokens_fn' not in model.generate.call_args.kwargs
    messages = processor.apply_chat_template.call_args.args[0]
    assert [message['role'] for message in messages] == ['system', 'user']
    assert 'JSON Schema' in messages[0]['content']
    model.generate.reset_mock()
    with pytest.raises(ValueError, match='max_input_tokens'):
        _generate(processor, model, None, {**payload, 'max_input_tokens': 2}, _parser().parse_args([]))
    with pytest.raises(ValueError, match='model context'):
        _generate(processor, model, None, {**payload, 'max_tokens': 20}, _parser().parse_args([]))
    model.generate.assert_not_called()
