import ast
from datetime import datetime, timezone
from pathlib import Path
import shutil

from ase import Atoms
from ase.io.trajectory import Trajectory


def _load_restart_helpers():
    source_path = Path(__file__).with_name("active_learning.py")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    names = {
        "AL_PERIODIC_RESTART_EVERY",
        "_archive_localal_state",
        "_training_frame_count",
        "_prune_periodic_restart_frames",
        "_write_training_frames",
    }
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in names for t in node.targets)
        )
    ]
    namespace = {
        "Path": Path,
        "Trajectory": Trajectory,
        "datetime": datetime,
        "timezone": timezone,
        "shutil": shutil,
        "_LOCALAL_STATE_FILENAMES": (
            "predicted.traj",
            "predicted_evaluated.traj",
            "converged.traj",
            "initial_struc.traj",
            "ml_summary.txt",
            "ml_time.txt",
        ),
    }
    exec(compile(ast.Module(nodes, []), source_path, "exec"), namespace)
    return namespace


def test_periodic_restart_archives_state_and_prunes_frames(tmp_path):
    helpers = _load_restart_helpers()
    assert helpers["AL_PERIODIC_RESTART_EVERY"] == 25
    training_path = tmp_path / "evaluated.traj"
    assert helpers["_training_frame_count"](training_path) == 0
    frames = [
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.7 + 0.08 * index, 0.0, 0.0]])
        for index in range(25)
    ]
    for index, frame in enumerate(frames):
        frame.info["energy"] = -10.0 + 0.001 * index
    helpers["_write_training_frames"](training_path, frames)
    (tmp_path / "ml_summary.txt").write_text("old state", encoding="utf-8")

    retained = helpers["_prune_periodic_restart_frames"](training_path, 3)
    archive_dir = helpers["_archive_localal_state"](
        tmp_path,
        training_path,
        reason="periodic",
    )
    helpers["_write_training_frames"](training_path, retained)

    assert 3 <= helpers["_training_frame_count"](training_path) <= 8
    assert retained[0].positions[1, 0] == frames[0].positions[1, 0]
    assert retained[-1].positions[1, 0] == frames[-1].positions[1, 0]
    assert helpers["_training_frame_count"](archive_dir / "evaluated.traj") == 25
    assert (archive_dir / "ml_summary.txt").read_text(encoding="utf-8") == "old state"
