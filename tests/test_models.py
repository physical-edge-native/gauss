from gauss import models


def test_fetched_models_match_the_lock():
    for robot in models.SOURCES:
        assert models.verify(robot) == []


def test_license_files_are_kept():
    assert "BSD" in (models.robot_dir("a2") / "LICENSE").read_text(encoding="utf-8")
    assert "Redistribution" in (models.robot_dir("go2") / "unitree_go2" / "LICENSE").read_text(encoding="utf-8")


def test_erg_license_files_are_kept():
    assert "MIT License" in (models.robot_dir("erg") / "LICENSE-MIT").read_text(encoding="utf-8")
    assert "Apache License" in (models.robot_dir("erg") / "LICENSE-APACHE").read_text(encoding="utf-8")


def test_ur5e_license_is_kept_and_the_arm_loads():
    text = (models.robot_dir("ur5e") / "universal_robots_ur5e" / "LICENSE").read_text(encoding="utf-8")
    assert "Redistribution" in text and "Neither the name of the copyright holder" in text  # BSD-3-Clause
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(models.xml_path("ur5e")))
    assert (m.nu, m.nq, m.nkey) == (6, 6, 1)
