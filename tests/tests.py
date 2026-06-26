import asyncio
import sys
from types import SimpleNamespace
from typing import Optional

import pytest
import snakemake.common.tests
from snakemake_interface_executor_plugins.executors.base import SubmittedJobInfo
from snakemake_executor_plugin_drmaa import Executor
from snakemake_executor_plugin_drmaa import ExecutorSettings
from snakemake_interface_executor_plugins.settings import ExecutorSettingsBase


class TestWorkflowsBase(snakemake.common.tests.TestWorkflowsLocalStorageBase):
    __test__ = True

    def get_executor(self) -> str:
        return "drmaa"

    def get_executor_settings(self) -> Optional[ExecutorSettingsBase]:
        return ExecutorSettings()


class DummyRateLimiter:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeLogger:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, msg):
        self.errors.append(msg)

    def warning(self, msg):
        self.warnings.append(msg)


class FakeSession:
    def __init__(
        self,
        *,
        retval,
        job_info=None,
        status_exception=None,
        wait_exception=None,
    ):
        self.retval = retval
        self.job_info = job_info
        self.status_exception = status_exception
        self.wait_exception = wait_exception
        self.wait_calls = []

    def jobStatus(self, external_jobid):
        if self.status_exception is not None:
            raise self.status_exception
        return self.retval

    def wait(self, external_jobid, timeout):
        self.wait_calls.append((external_jobid, timeout))
        if self.wait_exception is not None:
            raise self.wait_exception
        return self.job_info


def make_drmaa_module(monkeypatch):
    class ExitTimeoutException(Exception):
        pass

    class InternalException(Exception):
        pass

    class Session:
        TIMEOUT_NO_WAIT = 0

    drmaa = SimpleNamespace(
        Session=Session,
        ExitTimeoutException=ExitTimeoutException,
        InternalException=InternalException,
        JobState=SimpleNamespace(
            DONE="done",
            FAILED="failed",
            RUNNING="running",
            USER_SUSPENDED="user_suspended",
            SYSTEM_SUSPENDED="system_suspended",
        ),
    )
    monkeypatch.setitem(sys.modules, "drmaa", drmaa)
    return drmaa


def make_executor(tmp_path, session):
    executor = Executor.__new__(Executor)
    executor.session = session
    executor.status_rate_limiter = DummyRateLimiter()
    executor.suspended_msg = set()
    executor.logger = FakeLogger()
    executor.successes = []
    executor.errors = []
    executor.report_job_success = executor.successes.append
    executor.report_job_error = (
        lambda job_info, msg=None, **kwargs: executor.errors.append((job_info, msg))
    )
    jobscript = tmp_path / "jobscript.sh"
    jobscript.write_text("#!/bin/sh\nexit 1\n")
    job_info = SubmittedJobInfo(
        job=SimpleNamespace(jobid="job-1"),
        external_jobid="12345",
        aux={"jobscript": str(jobscript)},
    )
    return executor, job_info, jobscript


async def collect_jobs(generator):
    return [job async for job in generator]


def make_job_info(
    *,
    has_exited=True,
    has_signal=False,
    terminated_signal="",
    has_core_dump=False,
    was_aborted=False,
    exit_status=0,
):
    return SimpleNamespace(
        hasExited=has_exited,
        hasSignal=has_signal,
        terminatedSignal=terminated_signal,
        hasCoreDump=has_core_dump,
        wasAborted=was_aborted,
        exitStatus=exit_status,
    )


def test_done_with_zero_exit_status_reports_success(monkeypatch, tmp_path):
    drmaa = make_drmaa_module(monkeypatch)
    session = FakeSession(
        retval=drmaa.JobState.DONE,
        job_info=make_job_info(exit_status=0),
    )
    executor, job_info, jobscript = make_executor(tmp_path, session)

    still_running = asyncio.run(collect_jobs(executor.check_active_jobs([job_info])))

    assert still_running == []
    assert executor.successes == [job_info]
    assert executor.errors == []
    assert session.wait_calls == [("12345", drmaa.Session.TIMEOUT_NO_WAIT)]
    assert not jobscript.exists()


@pytest.mark.parametrize(
    ("job_info", "expected_msg"),
    [
        (make_job_info(exit_status=1), "non-zero exit status 1"),
        (
            make_job_info(
                has_exited=False,
                has_signal=True,
                terminated_signal="SIGTERM",
            ),
            "signal 'SIGTERM'",
        ),
        (make_job_info(was_aborted=True), "aborted"),
    ],
)
def test_done_terminal_failures_report_error(
    monkeypatch, tmp_path, job_info, expected_msg
):
    drmaa = make_drmaa_module(monkeypatch)
    session = FakeSession(retval=drmaa.JobState.DONE, job_info=job_info)
    executor, submitted_job_info, jobscript = make_executor(tmp_path, session)

    still_running = asyncio.run(
        collect_jobs(executor.check_active_jobs([submitted_job_info]))
    )

    assert still_running == []
    assert executor.successes == []
    assert len(executor.errors) == 1
    assert expected_msg in executor.errors[0][1]
    assert session.wait_calls == [("12345", drmaa.Session.TIMEOUT_NO_WAIT)]
    assert not jobscript.exists()


def test_failed_status_reports_error(monkeypatch, tmp_path):
    drmaa = make_drmaa_module(monkeypatch)
    session = FakeSession(
        retval=drmaa.JobState.FAILED,
        job_info=make_job_info(exit_status=0),
    )
    executor, job_info, jobscript = make_executor(tmp_path, session)

    still_running = asyncio.run(collect_jobs(executor.check_active_jobs([job_info])))

    assert still_running == []
    assert executor.successes == []
    assert len(executor.errors) == 1
    assert "reported as failed" in executor.errors[0][1]
    assert session.wait_calls == [("12345", drmaa.Session.TIMEOUT_NO_WAIT)]
    assert not jobscript.exists()


def test_running_status_is_kept_active(monkeypatch, tmp_path):
    drmaa = make_drmaa_module(monkeypatch)
    session = FakeSession(retval=drmaa.JobState.RUNNING)
    executor, job_info, jobscript = make_executor(tmp_path, session)

    still_running = asyncio.run(collect_jobs(executor.check_active_jobs([job_info])))

    assert still_running == [job_info]
    assert executor.successes == []
    assert executor.errors == []
    assert session.wait_calls == []
    assert jobscript.exists()


def test_terminal_wait_exception_reports_error(monkeypatch, tmp_path):
    drmaa = make_drmaa_module(monkeypatch)
    session = FakeSession(
        retval=drmaa.JobState.DONE,
        wait_exception=drmaa.ExitTimeoutException("not ready"),
    )
    executor, job_info, jobscript = make_executor(tmp_path, session)

    still_running = asyncio.run(collect_jobs(executor.check_active_jobs([job_info])))

    assert still_running == []
    assert executor.successes == []
    assert len(executor.errors) == 1
    assert "terminal job info was not yet available" in executor.errors[0][1]
    assert session.wait_calls == [("12345", drmaa.Session.TIMEOUT_NO_WAIT)]
    assert not jobscript.exists()
