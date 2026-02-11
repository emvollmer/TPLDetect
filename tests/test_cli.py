# tests/test_cli.py

from unittest.mock import patch, MagicMock

from typer.testing import CliRunner

from tpldetect.cli import app


runner = CliRunner()


def test_run_command_with_overrides(tmp_config_path) -> None:
    """
    Happy path for running the CLI app (with overrides).

    :param tmp_config_path: Path to temporary config file.
    """
    with (
        patch("multiprocessing.set_start_method"),
        patch("tpldetect.cli.configure_main_logging") as mock_log_init,
        patch("tpldetect.main.main") as mock_main,
    ):
        mock_log_init.return_value = MagicMock()

        result = runner.invoke(
            app,
            [
                "--cfg-path",
                str(tmp_config_path),
                "-o",
                "run.n_jobs=1000",
                "-o",
                "acquisition.uav=DJI_M300",
            ],
        )

        assert result.exit_code == 0, f"CLI failed with: {result.stdout}"
        assert mock_main.called

        called_cfg = mock_main.call_args[0][0]
        assert called_cfg.run.n_jobs == 1000
        assert called_cfg.acquisition.uav == "DJI_M300"
