from __future__ import annotations


def summarize_prompt(text: str) -> str:
    return (
        "競馬メモを日本語で短く要約してください。推測は禁止。JSONのみ。"
        ' {"summary":"40字以内","salient_points":["15字以内","15字以内"]}\n'
        f"本文:\n{text}"
    )


def observations_prompt(text: str) -> str:
    return (
        "日本語で観察メモを抽出してください。最終予想は禁止。JSONのみ。"
        " observation_type は buyable_loss,danger_favorite,workout_positive,race_review,condition_note,pace_note,intent_note,unknown のどれかのみ。"
        " race_id と horse_id は本文に明示される場合のみ入れる。"
        ' {"observations":[{"observation_type":"condition_note","observation_text":"20字以内","confidence":0.7,"time_validity":"pre_race","race_id":"R20180001","horse_id":"H0001"}]}\n'
        f"本文:\n{text}"
    )


def reasoning_prompt(target_summary: str, similar_cases: str, observations: str) -> str:
    return (
        "あなたは競馬のケース類推メモ担当です。勝率を断定せず、過去ケースからの示唆だけを書きます。"
        " JSONのみを返してください。"
        ' 形式: {"upside_notes": ["..."], "danger_notes": ["..."], "fit_notes": ["..."], "human_review_points": ["..."], "confidence": 0.0}\n\n'
        f"対象ケース:\n{target_summary}\n\n"
        f"類似ケース:\n{similar_cases}\n\n"
        f"外部観察:\n{observations}"
    )


def race_digest_prompt(context_json: str) -> str:
    return (
        "あなたは競馬の中間集約メモ担当です。"
        " 単勝予想は禁止。与えられた集約データだけから race 単位の要点を短く整理してください。"
        " JSONのみを返してください。"
        ' 形式: {"digest_summary":"60字以内","signals":["20字以内"],"risks":["20字以内"],"review_points":["20字以内"],"confidence":0.0}\n\n'
        f"集約データ:\n{context_json}"
    )


def horse_digest_prompt(context_json: str) -> str:
    return (
        "あなたは競馬の馬別プロファイル整理担当です。"
        " 最終予想は禁止。与えられた集約データだけから horse 単位の継続シグナルを整理してください。"
        " JSONのみを返してください。"
        ' 形式: {"digest_summary":"60字以内","strengths":["20字以内"],"risks":["20字以内"],"watch_points":["20字以内"],"confidence":0.0}\n\n'
        f"集約データ:\n{context_json}"
    )


def corpus_reasoning_prompt(context_json: str) -> str:
    return (
        "あなたは競馬の情報編纂責任者です。"
        " 最終予想は禁止。与えられた race_digest と horse_digest と全体統計から、"
        " 今後の比較観点や監視すべきパターンを整理してください。"
        " JSONのみを返してください。"
        ' 形式: {"theses":["25字以内"],"emerging_patterns":["25字以内"],"watchlist":["25字以内"],"review_points":["25字以内"],"confidence":0.0}\n\n'
        f"集約データ:\n{context_json}"
    )
