"""The upload script is checked against a fake Hub client: nothing is sent."""

import json

import scripts.upload_to_hf as upload_module


def test_upload_is_one_commit_with_weights_config_and_card(monkeypatch, tmp_path):
    commits = []

    class FakeApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, **kwargs):
            pass

        def create_commit(self, **kwargs):
            commits.append(kwargs)

    monkeypatch.setattr(upload_module, "HfApi", FakeApi)
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"weights")
    upload_module.upload("someone/model", str(weights), training_summary="trained on test data")

    (commit,) = commits
    files = {op.path_in_repo: op.path_or_fileobj for op in commit["operations"]}
    assert set(files) == {"final_trained_draft_85m.pt", "config.json", "README.md"}
    assert json.loads(files["config.json"])["vocab_size"] == 151936
    card = files["README.md"].decode()
    assert "trained on test data" in card
    assert "@@" not in card and "__" not in card.replace("__init__", "")
