def _clean(text):
    return str(text or "").strip()


def _context(task_name="", split_unit="", generalization="", task_prompt=""):
    return " ".join(
        item.lower()
        for item in [
            _clean(task_name),
            _clean(split_unit),
            _clean(generalization),
            _clean(task_prompt),
        ]
        if item
    )


def _clip(text, max_chars):
    text = _clean(text)
    if not text or max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def radar_task_prompt_design(task_name="", split_unit="", generalization="", task_prompt=""):
    ctx = _context(task_name, split_unit, generalization, task_prompt)

    design = {
        "setting": "radar sea-clutter amplitude forecasting",
        "condition": "the observed and forecast windows follow the configured radar split",
        "invariance": "stable temporal dynamics, local fluctuation, burst patterns, autocorrelation, and relative time",
        "anchors": [
            "radar sea clutter amplitude",
            "temporal fluctuation",
            "burst amplitude pattern",
            "long horizon forecasting",
            "relative timestamp",
            "scale robust dynamics",
        ],
    }

    if "few_shot" in ctx or "few shot" in ctx or "limited" in ctx or "train20" in ctx:
        design.update(
            {
                "setting": "few-shot radar sea-clutter forecasting",
                "condition": "only a limited early chronological segment is observed before later holdouts",
                "invariance": "coarse trend, local fluctuation, recurrence, and robust short-sample evidence",
                "anchors": [
                    "few shot adaptation",
                    "limited training samples",
                    "short observed segment",
                    "later chronological holdout",
                    "robust temporal recurrence",
                ],
            }
        )
    elif "cross_dataset" in ctx or "ipix" in ctx or "cross-dataset" in ctx or "sensor" in ctx:
        design.update(
            {
                "setting": "cross-dataset radar sea-clutter transfer",
                "condition": "RadarJournal and IPIX may differ in sensor setup, polarization, sampling condition, and amplitude scale",
                "invariance": "dataset-invariant sea-clutter dynamics, relative amplitude variation, and robust periodic structure",
                "anchors": [
                    "cross dataset transfer",
                    "IPIX RadarJournal shift",
                    "sensor shift",
                    "polarization shift",
                    "dataset invariant dynamics",
                    "scale robust fluctuation",
                ],
            }
        )
    elif "range_bin" in ctx or "range bin" in ctx or "held_out_range" in ctx or "held out range" in ctx:
        design.update(
            {
                "setting": "cross-range-bin radar sea-clutter forecasting",
                "condition": "range-bin identity changes while source file and sea condition are mostly shared",
                "invariance": "range-invariant temporal fluctuation, local burst shape, autocorrelation, and relative amplitude dynamics",
                "anchors": [
                    "range bin generalization",
                    "held out range bins",
                    "range invariant dynamics",
                    "spatial transfer",
                    "local burst shape",
                ],
            }
        )
    elif "cross_sea_state" in ctx or "sea state" in ctx or "sea-condition" in ctx or "wave condition" in ctx:
        design.update(
            {
                "setting": "cross-sea-state radar sea-clutter forecasting",
                "condition": "sea condition changes can alter amplitude scale, variance, burstiness, and fluctuation statistics",
                "invariance": "sea-condition-robust temporal structure, relative changes, and stable clutter dynamics",
                "anchors": [
                    "sea state shift",
                    "wave condition change",
                    "domain generalization",
                    "burstiness variation",
                    "scale invariant fluctuation",
                    "sea condition robust dynamics",
                ],
            }
        )
    elif "original_time_split" in ctx or "chronological" in ctx or "in_domain" in ctx or "in-domain" in ctx:
        design.update(
            {
                "setting": "in-domain chronological radar sea-clutter forecasting",
                "condition": "later windows share the same source and sea condition as the observed history",
                "invariance": "recent temporal dynamics, trend, local fluctuation, and recurrence within the same condition",
                "anchors": [
                    "chronological split",
                    "in domain forecasting",
                    "temporal extrapolation",
                    "same source condition",
                    "recent temporal dynamics",
                    "stable recurrence",
                ],
            }
        )

    design["task_name"] = _clean(task_name)
    design["split_unit"] = _clean(split_unit)
    design["generalization"] = _clean(generalization)
    design["task_context"] = _clean(task_prompt)
    return design


def compact_task_prompt(task_name="", split_unit="", generalization="", task_prompt="", include_context=True,
                        max_context_chars=160):
    design = radar_task_prompt_design(task_name, split_unit, generalization, task_prompt)
    parts = [
        f"Radar setting: {design['setting']}.",
        f"Split condition: {design['condition']}.",
        f"Relevant temporal evidence: {design['invariance']}.",
    ]
    if design["split_unit"]:
        parts.append(f"Split unit: {design['split_unit']}.")
    if design["generalization"]:
        parts.append(f"Generalization target: {design['generalization']}.")
    if include_context and design["task_context"]:
        parts.append(f"Protocol note: {_clip(design['task_context'], max_context_chars)}")
    return " ".join(parts)


def task_anchor_phrases(task_name="", split_unit="", generalization="", task_prompt="", anchor_words=""):
    design = radar_task_prompt_design(task_name, split_unit, generalization, task_prompt)
    phrases = list(design["anchors"])
    phrases.extend(
        [
            design["setting"],
            design["condition"],
            design["invariance"],
        ]
    )
    if design["split_unit"]:
        phrases.append(f"split unit {design['split_unit']}")
    if design["generalization"]:
        phrases.append(f"generalization target {design['generalization']}")
    if design["task_context"]:
        phrases.append(_clip(design["task_context"], 128))
    phrases.extend(
        item.strip()
        for item in str(anchor_words or "").replace(";", ",").split(",")
        if item.strip()
    )

    deduped = []
    seen = set()
    for phrase in phrases:
        key = phrase.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(phrase)
    return deduped
