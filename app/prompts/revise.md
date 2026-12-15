<job_description>
{{jd}}
</job_description>

<employers count="{{count}}">
{{companies}}
</employers>
{{projects}}
<candidate_facts>
{{facts}}
</candidate_facts>

<candidate_hints>
{{hints}}
</candidate_hints>
{{certifications}}
<jd_analysis>
Must-have skills: {{must_haves}}
Keywords: {{keywords}}
</jd_analysis>

<career_plan>
{{plan}}
</career_plan>

<previous_draft>
{{draft}}
</previous_draft>

{{marker}}: {{problems}}

Revise the previous draft to fix only these problems. The job description analysis, the career plan and the number of bullets per employer are final, and everything you do not return is kept word for word. Return only what you change:
- headline, summary: the complete new text, or "" to keep the draft's.
- specialties: the complete new list (6 short areas, the most important first), or [] to keep the draft's.
{{titles_line}}
- bullets: one entry for each bullet you change: its company_index, its bullet_index (the number in [brackets] before it in the draft, counting from 0 within each employer) and the complete new bullet without the [number]. Leave out every bullet that stays the same; never add, remove or reorder bullets.
- skill_changes: one entry for each skill you replace: "old" exactly as the draft lists it and "new" (or "" to remove it); [] when the skills stay.
Every sentence you rewrite must still follow the rules for its section, keep the must-have phrases it already shows, and keep the candidate's own figures exactly: each bullet fills one full line or two full lines, never three (a bullet line holds about {{bullet_line}} characters with spaces: about {{bullet_one}} characters, or {{bullet_two}}), and the summary keeps its 3 sentences on three full lines, its last line nearly full (a summary line holds about {{summary_line}} characters: about {{summary_three}} characters in all); after the title, every part of the summary backs it (its level, its field and its kind of work, as the bullets show them), with the years in the title's field only as the SUMMARY rule allows, and "now" before newer work such as LLM agents, so the total years never read as years in it; the summary names an industry, or a rule such as HIPAA or SOC 2, only when the job's domain is that industry or the JD asks for it, and a JD term only for the work it describes; the specialties name an industry only when it is the job's own; the skills list every AI coding tool the bullets or the summary name; {{headline_line}} Return one JSON object that follows the schema exactly.
