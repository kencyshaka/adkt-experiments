def test_load_yaml_missing(tmp_path):
    from common.util import load_yaml
    p = tmp_path / "notexists.yaml"
    assert load_yaml(str(p)) is None
