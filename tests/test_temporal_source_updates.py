from model.temporal.runtime import temporal_deployment as deployment


def test_operational_updates_build_cumulative_rainfall_after_rainfall(monkeypatch):
    calls = []
    monkeypatch.setattr(deployment, "_sync_runtime_config_from_row", lambda row: None)
    for module, name in (
        (deployment.process_victoria, "victoria"),
        (deployment.process_albert, "albert"),
        (deployment.process_kyoga, "kyoga"),
        (deployment.process_rainfall, "rainfall_station"),
        (deployment.process_teleconnections, "teleconnections"),
    ):
        monkeypatch.setattr(module, f"update_{name.split('_')[0]}", lambda n=name: calls.append(n))
    monkeypatch.setattr(deployment.process_inundation_viirs, "update_inundation", lambda: calls.append("inundation"))
    monkeypatch.setattr(deployment, "get_cfg", lambda key, default=None: False)
    monkeypatch.setattr(
        deployment.process_gridded_rainfall,
        "update_gridded_rainfall",
        lambda: calls.append("gridded_rainfall"),
    )
    monkeypatch.setattr(
        deployment.process_gridded_rainfall_cumulative,
        "update_gridded_rainfall_cumulative",
        lambda: calls.append("cumulative_rainfall"),
    )
    monkeypatch.setattr(
        deployment.process_gridded_moisture,
        "update_gridded_moisture",
        lambda: calls.append("gridded_moisture"),
    )

    deployment.update_temporal_sources_for_best_model({"inundation_product": "viirs"})

    assert calls.index("gridded_rainfall") < calls.index("cumulative_rainfall")
    assert calls.index("cumulative_rainfall") < calls.index("gridded_moisture")
