"""Exercise actual token masks with a tiny local tokenizer, without loading models."""
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np
import pytest

from harnessedit.serving.qwen3_vl import _generate, _parser, _structured_output_messages


def test_schema_instruction_remains_in_first_system_message():
    source = [{'role': 'system', 'content': 'distill'}, {'role': 'user', 'content': 'cases'}]
    result = _structured_output_messages(source, {'type': 'json_schema', 'json_schema': {'schema': {'type': 'object'}}})
    assert [message['role'] for message in result] == ['system', 'user']
    assert 'distill' in result[0]['content'] and 'JSON Schema' in result[0]['content']
    assert source[0]['content'] == 'distill'


def test_token_mask_blocks_unknown_method_and_allows_valid_json():
    pytest.importorskip('lmformatenforcer')
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    from harnessedit.serving.qwen3_vl import _structured_prefix
    chars = [chr(index) for index in range(32, 127)]
    vocab = {char: index for index, char in enumerate(chars)}
    vocab['<eos>'] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token='<eos>'))
    tokenizer.pre_tokenizer = pre_tokenizers.Split('', behavior='isolated')
    tokenizer.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token='<eos>', unk_token='<eos>')
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['method'],
              'properties': {'method': {'type': 'string', 'enum': ['Reason', 'Constrain']}}}
    prefix = _structured_prefix(tokenizer, {'type': 'json_schema', 'json_schema': {'schema': schema}})
    ids = [tokenizer.eos_token_id]
    for char in '{"method":"':
        allowed = prefix(0, np.array(ids))
        assert vocab[char] in allowed
        ids.append(vocab[char])
    allowed = prefix(0, np.array(ids))
    assert vocab['R'] in allowed and vocab['I'] not in allowed
    for char in 'Reason"}':
        assert vocab[char] in prefix(0, np.array(ids))
        ids.append(vocab[char])
    assert tokenizer.eos_token_id in prefix(0, np.array(ids))


def test_serving_passes_constraint_to_generate_and_checks_full_input_budget():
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
    prefix = Mock()
    with patch('harnessedit.serving.qwen3_vl._structured_prefix', return_value=prefix):
        _generate(processor, model, SimpleNamespace(inference_mode=nullcontext), payload, _parser().parse_args([]))
        assert model.generate.call_args.kwargs['prefix_allowed_tokens_fn'] is prefix
        model.generate.reset_mock()
        with pytest.raises(ValueError, match='max_input_tokens'):
            _generate(processor, model, None, {**payload, 'max_input_tokens': 2}, _parser().parse_args([]))
        with pytest.raises(ValueError, match='model context'):
            _generate(processor, model, None, {**payload, 'max_tokens': 20}, _parser().parse_args([]))
        model.generate.assert_not_called()
