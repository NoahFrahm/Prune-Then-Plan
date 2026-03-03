# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.
from typing import Any, Optional, List
from flask import Flask, jsonify, request


class ServerMixin:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def process_payload(self, payload: dict) -> dict:
        raise NotImplementedError


def host_model(
    model: Any, name: str, endpoints: dict, port: int = 12182, host: str = "localhost"
) -> None:
    """
    Hosts a model as a REST API using Flask.
    """
    app = Flask(__name__)

    for endpoint in endpoints.keys():
        route = f"/{name}/{endpoint}"

        @app.route(route, methods=["POST"], endpoint=f"{name}_{endpoint}")
        def process_request(endpoint=endpoint):
            payload = request.json
            return jsonify(model.process_payload(payload, endpoint))

    @app.route("/health")
    def health_check():
        return jsonify({"status": "ok"}), 200

    app.run(host=host, port=port, threaded=False, processes=1)