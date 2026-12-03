"""Minimal trusted Python provider extension.

Select it with REASONTREE_PROVIDER=python-module and
REASONTREE_PROVIDER_MODULE=examples.custom_provider:create_provider.
"""

from reasontree.models import Candidate, ProviderResponse


class MyProvider:
    name = "my-local-adapter"
    model_name = "my-model-runtime"

    def propose(self, task, node, *, limit, temperature, seed):
        # Replace this example with your own local inference runtime. Return complete,
        # JSON-serializable successor states; do not return secrets in metadata.
        return ProviderResponse(
            candidates=[
                Candidate(
                    state={**node.state, "working_state": ["Replace this stub with model output"]},
                    action="Custom model continuation",
                    summary="Example adapter only; no inference is performed here.",
                    score=0.1,
                    is_solution=False,
                )
            ][:limit]
        )

    def answer(self, task, *, temperature, seed):
        # This is the separate one-call baseline prompt contract. Implement it using
        # your model's direct-answer path; the sample does not perform inference.
        return ProviderResponse(
            candidates=[
                Candidate(
                    state={**task.initial_state, "answer": None},
                    action="Direct answer",
                    summary="Example adapter only; replace with a single-pass model answer.",
                    score=1.0,
                    is_solution=False,
                )
            ]
        )


def create_provider() -> MyProvider:
    return MyProvider()
