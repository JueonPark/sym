from unittest.mock import Mock, call

from bench.real_workloads.cogvideo import WeightWindow


def test_limit_waits_for_oldest_consumer_before_third_load():
    stream = Mock()
    done = [Mock() for _ in range(4)]
    stream.record_event.side_effect = done
    window = WeightWindow()
    for i in range(4):
        window.before_load()
        assert [e.synchronize.call_count for e in done] == [int(j < i - 1) for j in range(4)]
        window.after_use(stream)
    assert stream.mock_calls == [call.record_event()] * 4


def test_pressure_check_is_once_per_sym_request_and_can_be_disabled():
    cuda = Mock()
    assert WeightWindow.for_request(cuda, "cuda:1", 0) is None
    cuda.mem_get_info.assert_not_called()
    cuda.mem_get_info.return_value = (1024, 4096)
    assert WeightWindow.for_request(cuda, "cuda:1", 1024) is None
    assert isinstance(WeightWindow.for_request(cuda, "cuda:1", 1025), WeightWindow)
    assert cuda.mem_get_info.call_args_list == [call("cuda:1")] * 2
