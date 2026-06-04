from __future__ import annotations

from pathlib import Path

from src.utils.taxonomy import load_primary_families, load_secondary_tags, load_taxonomy


def test_load_taxonomy_csv_parses_terms_and_booleans(tmp_path: Path) -> None:
    csv = tmp_path / "tax.csv"
    csv.write_text(
        "\n".join(
            [
                "category_id,category_name,transcript_keywords,negative_keywords,scoreboard_change_required,threshold,enabled",
                "winning_goal,Winning goal,goal|scores,offside,true,1.5,true",
                "disabled,Disabled,test,,false,1.0,false",
            ]
        ),
        encoding="utf-8",
    )

    rules = load_taxonomy(csv)
    assert len(rules) == 2
    r0 = rules[0]
    assert r0.category_id == "winning_goal"
    assert "goal" in r0.transcript_keywords
    assert r0.scoreboard_change_required is True
    assert r0.enabled is True
    assert rules[1].enabled is False


def test_load_primary_families_and_secondary_tags(tmp_path: Path) -> None:
    primary = tmp_path / "primary.csv"
    primary.write_text(
        "\n".join(
            [
                "family_id,family_name,transcript_keywords,negative_keywords,audio_cues,visual_cues,scoreboard_change_required,scoreboard_change_bonus,replay_bonus,late_minute_bonus,min_match_minute,max_match_minute,score_weight,threshold,pre_roll_sec,post_roll_sec,target_clip_sec,enabled",
                "goal,Goal,goal|scores,,crowd_spike,,false,30,10,8,0,130,100,55,10,18,30,true",
                "celebration,Celebration,celebration,,crowd_spike,,false,0,true,false,0,130,80,45,6,14,24,true",
            ]
        ),
        encoding="utf-8",
    )
    secondary = tmp_path / "tags.csv"
    secondary.write_text(
        "\n".join(
            [
                "tag_id,tag_name,transcript_keywords,negative_keywords,audio_cues,visual_cues,late_minute_bonus,score_weight,threshold,enabled",
                "epic_force,Epic Force,unbelievable|what a strike,,,replay,6,90,60,true",
                "controversial,Controversial,var|review,,,replay,0,80,55,true",
            ]
        ),
        encoding="utf-8",
    )

    fams = load_primary_families(primary)
    assert {f.category_id for f in fams} == {"goal", "celebration"}
    assert next(f for f in fams if f.category_id == "goal").scoreboard_change_bonus == 30.0
    g = next(f for f in fams if f.category_id == "goal")
    assert g.replay_bonus is True and g.replay_bonus_points == 10.0
    assert g.late_minute_bonus is True and g.late_minute_bonus_points == 8.0

    tags = load_secondary_tags(secondary)
    assert {t.category_id for t in tags} == {"epic_force", "controversial"}
    ep = next(t for t in tags if t.category_id == "epic_force")
    assert ep.late_minute_bonus is True and ep.late_minute_bonus_points == 6.0
