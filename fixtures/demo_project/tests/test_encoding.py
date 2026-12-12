"""Chinese/Unicode handling tests (all passing)."""


def test_chinese_string_roundtrip():
    greeting = "你好，世界"
    assert greeting[::-1] == "界世，好你"


def test_unicode_report_payload():
    report = {"状态": "通过", "模块": "calculator", "用例数": 7}
    assert report["状态"] == "通过"
    assert report["用例数"] == 7
