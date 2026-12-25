"""Post-run request/chunk-to-device-batch joins. No CUDA calls or time guessing."""


def join(records, associations):
    def key_for(value):
        dispatch = value.get("dispatch_id")
        return tuple(value.get(k) for k in ("run_id", "rank", "module")) + (
            ("dispatch", dispatch)
            if dispatch is not None
            else ("batch", value.get("batch")),
        )

    index = {}
    for value in associations:
        key = key_for(value)
        if any(v is None for v in key[:3]) or key[-1][1] is None or key in index:
            raise ValueError("missing or duplicate batch association")
        requests = value.get("requests")
        if not isinstance(requests, list) or not requests:
            raise ValueError("batch association requires request chunks")
        seen = set()
        for request in requests:
            if (
                not isinstance(request, dict)
                or not request.get("request_id")
                or "chunk_id" not in request
            ):
                raise ValueError("request_id and explicit chunk_id required")
            identity = (request["request_id"], request["chunk_id"])
            if identity in seen:
                raise ValueError("duplicate request chunk in batch")
            seen.add(identity)
        execution = value.get("execution", "unknown")
        if execution not in ("unknown", "eager", "full_graph", "piecewise_graph"):
            raise ValueError("execution must describe actual dispatch")
        index[key] = value
    output, matched = [], set()
    for record in records:
        record = dict(record)
        key = key_for(record)
        association = index.get(key)
        record["request_association_validated"] = association is not None
        if association is not None:
            matched.add(key)
            record["request_chunks"] = association["requests"]
            record["execution_source"] = association.get(
                "execution_source", "explicit_sidecar"
            )
            if association.get("execution", "unknown") != "unknown":
                recorded = record.get("execution", "unknown")
                if recorded not in ("unknown", association["execution"]):
                    raise ValueError(
                        "profile and scheduler dispatch identities disagree"
                    )
                record["execution"] = association["execution"]
        output.append(record)
    return output, {
        "linked_batches": len(matched),
        "unlinked_records": sum(not r["request_association_validated"] for r in output),
        "unused_associations": len(set(index) - matched),
        "note": "explicit scheduler sidecar only; no alignment by wall time, no summation of segment D into batch D",
    }
