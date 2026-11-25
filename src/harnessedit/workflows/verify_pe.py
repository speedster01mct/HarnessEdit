from dataclasses import replace
from pathlib import Path

from harnessedit.schemas import InputItem
from harnessedit.workflows.base import BasePEWorkflow


class VerifyPEWorkflow(BasePEWorkflow):
    name = "VerifyPE"

    def _run(self, state):
        self._assemble(state, passthrough=True)
        self._generate(state)
        path = Path(state.run_dir) / "initial_image.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(state.generator_output)
        self._verify(state, refine=True)
        value = state.generator_input
        state.generator_input = replace(value,
            prompt=state.verification.edit_instruction,
            images=[InputItem("initial_output", "edit_base", data=state.generator_output,
                              path=str(path), producer="generator"), *value.images[1:]],
            provenance={"prompt": ["Verify"], "images": ["Generator", "user"]})
        self._begin_pass(1)
        self._generate(state, attempt_index=1)

    def _after_generation(self, state):
        pass  # The diagnostic and second edit are already part of this workflow.
