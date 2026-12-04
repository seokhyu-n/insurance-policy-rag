from rag import embed


def test_cache_path_same_inputs_same_file():
    assert embed.cache_path("m", ["가", "나"]) == embed.cache_path("m", ["가", "나"])


def test_cache_path_changes_with_environment(monkeypatch):
    monkeypatch.setattr(embed, "env_tag", lambda: "st1-torch1-cpu-prefix1")
    cpu = embed.cache_path("m", ["가"])
    monkeypatch.setattr(embed, "env_tag", lambda: "st1-torch1-cuda-prefix1")
    gpu = embed.cache_path("m", ["가"])
    monkeypatch.setattr(embed, "env_tag", lambda: "st1-torch2-cpu-prefix1")
    newer = embed.cache_path("m", ["가"])
    assert len({cpu, gpu, newer}) == 3


def test_cache_path_changes_with_model_and_text():
    base = embed.cache_path("m1", ["가"])
    assert embed.cache_path("m2", ["가"]) != base
    assert embed.cache_path("m1", ["나"]) != base


def test_env_tag_has_versions_device_and_prefix_rule():
    tag = embed.env_tag()
    assert tag.startswith("st") and "-torch" in tag
    assert ("-cpu-" in tag) or ("-cuda-" in tag)
    assert tag.endswith(f"prefix{embed.PREFIX_RULE_VERSION}")
