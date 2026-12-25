"""Synthetic test-only data for the public catalog-free distribution."""
import pytest
from unittest.mock import patch
from astrbot_plugin_image_generation.core.shared import nai_artist_pool as pool

@pytest.fixture(autouse=True)
def synthetic_catalog_for_new_tests(request, monkeypatch):
    if request.module.__name__.split(".")[-1] not in {
        "test_image_planning","test_nai_full_chain","test_gpt_image_context","test_nai_art_direction"
    }:
        return
    original=pool._read_catalog
    def read(path=pool.CATALOG_PATH):
        if path != pool.CATALOG_PATH: return original(path)
        groups,_,version=original(path)
        facets={}
        for code,group in groups.items():
            group["tags"]=[f"artist:synthetic fixture {code} {i}" for i in range(60)]
            for i,tag in enumerate(group["tags"]):
                facets[tag]={"eyes":["natural" if i%2 else "round"],"face":["soft"],"presentation":["gentle"]}
        return groups,facets,version
    monkeypatch.setattr(pool,"_read_catalog",read)
    monkeypatch.setattr(pool,"UNWEIGHTED_ARTIST_TAGS",frozenset({"artist:synthetic guarded artist","artist:synthetic guarded artist two"}))
