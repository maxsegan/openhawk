from cv.pipeline import gpu_mps


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(gpu_mps.SWITCH, raising=False)
    monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    assert gpu_mps.apply() == {}
    assert "CUDA_MPS_PIPE_DIRECTORY" not in gpu_mps.os.environ


def test_on_starts_daemon_once_with_physical_indexing(monkeypatch, tmp_path):
    calls = []
    state = {"up": False}

    def fake_run(cmd, input=None, env=None, check=False, **kw):
        calls.append((cmd, input, dict(env or {})))
        if cmd == [gpu_mps.CONTROL, "-d"]:
            (tmp_path / f"tennis-mps-{gpu_mps.os.getuid()}-1_3" / "pipe" / "control").touch()
            state["up"] = True

        class R:
            returncode = 0 if state["up"] else 1

        return R()

    monkeypatch.setattr(gpu_mps.os, "environ", dict(gpu_mps.os.environ))  # apply() exports
    monkeypatch.setenv(gpu_mps.SWITCH, "on")
    monkeypatch.setenv(gpu_mps.CARDS, "1,3")
    monkeypatch.setenv("TENNIS_GPU_MPS_DIR", str(tmp_path))
    monkeypatch.setattr(gpu_mps.subprocess, "run", fake_run)
    env = gpu_mps.apply()
    assert env["CUDA_MPS_PIPE_DIRECTORY"].endswith("-1_3/pipe")
    starts = [c for c in calls if c[0] == [gpu_mps.CONTROL, "-d"]]
    assert len(starts) == 1 and starts[0][2]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    gpu_mps.ensure()  # already running: no second daemon
    assert len([c for c in calls if c[0] == [gpu_mps.CONTROL, "-d"]]) == 1


def test_vllm_servers_stay_ordinary_contexts(monkeypatch, tmp_path):
    """fit-gpu-share: children of an MPS-enabled queue are clients, but the VLMs are not."""
    from cv.pipeline import event_cascade_models as models

    seen = {}

    class FakePopen:
        pid = 1

        def __init__(self, command, env=None, **kwargs):
            seen.update(env)

        def poll(self):
            return 0

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/x/pipe")
    monkeypatch.setenv("CUDA_MPS_LOG_DIRECTORY", "/tmp/x/log")
    import subprocess  # vllm_servers imports it locally

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    with models.vllm_servers({0: ["true"]}, tmp_path):
        pass
    assert seen["CUDA_VISIBLE_DEVICES"] == "0"
    assert not any(k.startswith("CUDA_MPS_") for k in seen)
