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


class FakeSession:
    def __init__(
        self,
        *,
        retval,
        job_info=None,
        wait_exception=None,
    ):
        self.retval = retval
        self.job_info = job_info
        self.wait_exception = wait_exception
        self.wait_calls = []

    def jobStatus(self, external_jobid):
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
    executor.logger = SimpleNamespace(error=lambda msg: None, warning=lambda msg: None)
    executor.successes = []
    executor.errors = []
    executor.report_job_success = executor.successes.append
    executor.report_job_error = executor.errors.append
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


def make_job_info(exit_status):
    return SimpleNamespace(
        hasExited=True,
        hasSignal=False,
        wasAborted=False,
        exitStatus=exit_status,
    )


@pytest.mark.parametrize(
    ("exit_status", "reports_success"),
    [
        (0, True),
        (1, False),
    ],
)
def test_done_status_uses_drmaa_exit_status(
    monkeypatch, tmp_path, exit_status, reports_success
):
    drmaa = make_drmaa_module(monkeypatch)
    session = FakeSession(
        retval=drmaa.JobState.DONE,
        job_info=make_job_info(exit_status),
    )
    executor, job_info, jobscript = make_executor(tmp_path, session)

    still_running = asyncio.run(collect_jobs(executor.check_active_jobs([job_info])))

    assert still_running == []
    assert executor.successes == ([job_info] if reports_success else [])
    assert executor.errors == ([] if reports_success else [job_info])
    assert session.wait_calls == [("12345", drmaa.Session.TIMEOUT_NO_WAIT)]
    assert not jobscript.exists()


def test_done_wait_timeout_keeps_job_active(monkeypatch, tmp_path):
    drmaa = make_drmaa_module(monkeypatch)
    session = FakeSession(
        retval=drmaa.JobState.DONE,
        wait_exception=drmaa.ExitTimeoutException("not ready"),
    )
    executor, job_info, jobscript = make_executor(tmp_path, session)

    still_running = asyncio.run(collect_jobs(executor.check_active_jobs([job_info])))

    assert still_running == [job_info]
    assert executor.successes == []
    assert executor.errors == []
    assert session.wait_calls == [("12345", drmaa.Session.TIMEOUT_NO_WAIT)]
    assert jobscript.exists()
