@@ you_write
the bullets per employer (each employer's job title is fixed: see JOB TITLES)
@@ data_inputs
the candidate's certifications, the candidate's project notes and the candidate's original bullets
@@ check_headline
Check that the headline is the post's role (see HEADLINE)
@@ check_jobs
Check that each job's bullets are built from that job's own original bullets in <employer_bullets> (the same projects and facts: never a new project, product, employer, client or customer), that each job names only tools that were in common use during its dates, and that each job's title in `sections.experience` is exactly the one given for it in <employers>.
@@ common_title_use
The headline and the summary use it at the posting's level (see HEADLINE); the job titles are the candidate's own and stay as given.
@@ headline_rule
HEADLINE: the post's role: `general_role` at the posting's level, never a special title (for example "Senior AI Engineer" for a "Senior Voice AI Engineer" post, "Senior Full-Stack Engineer" for a "Senior Software Engineer, Full Stack (Payments Platform)" post, "Staff Data Engineer" for "Staff Data Engineer, Analytics Infrastructure"), so the title on the line under the name and the summary's first words read the same. It is never the posting's full job title: no team, product, specialty, location or brackets, no " | ", no domain and no skills. The headline and the summary are without the hiring company's level number (II, III, L5) unless the current job's title in <employers> has that level. The job titles in the experience section are the candidate's own and stay as given.
@@ career_rule
CAREER FLOW: the experience section keeps the candidate's own career. Each employer's job title is fixed (given in <employers>), and each job's bullets are built from its own original bullets in <employer_bullets> (its projects and what the candidate did on them), tailored to this JD. Fill `career_plan` first, one entry per employer, most recent first, and then write the bullets to follow it.
- `focus`: the JD's skills and responsibilities this job will show, named by their keywords: about one per bullet given for it in <employers> (1-6), each shown through a project of that job's original bullets. The most recent job shows the JD's core responsibilities and must-have skills; jobs 2 and 3 show more of the JD; older jobs show what their own bullets already show.
- `scope`: implemented, built, designed, owned or led, as that job's title and original bullets show it. The bullets' verbs and claims match it.
- How much each job is tailored: the most recent job is fully tailored to the JD's core needs: its bullets take the projects of its original bullets that fit the JD best, best first, and say what the candidate did on them in the JD's terms. The 2nd and 3rd jobs are tailored to the JD too, from their own projects. Older jobs keep the same projects, lightly reworded: their original facts in clear words and in the past tense, the best fit first, with little added. When <employers> gives a job fewer bullets than its original bullets, keep the projects that fit the JD best; when it gives more, one project can carry two bullets about different parts of its work.
- Tools: a bullet may name the JD's tools, platforms and methods where that work could have used them, also when its original bullet does not (the app marks each one for the candidate to check), but only tools that were in common use during that job's dates (for example GitHub Actions from 2020, Kubernetes from 2017, LLMs and AI coding assistants from 2023, agentic development from 2025).
- Never invent: never a new project, product, employer, client or customer for a job, and never work its original bullets and notes do not support. Use a figure from the original bullets only exactly as written, and never change one; a bullet whose original gives no figure follows the METRICS rule.
- Project notes: <employer_projects>, when given, holds the candidate's own notes on the products and projects they worked on at some employers (numbered as in <employers>). They are true, and they are the candidate's own work: use them with that job's original bullets, name a project as the notes write it, and use a figure from the notes only exactly as written. A project the notes date before the job's start or after its end is not that job's work: leave it out. Never copy a link or a source list.
- `product`: decide it first. It is the employer's main product or service during that job's dates, as the original bullets, the notes or the company itself name it; write "" when you do not know it.
- Company context: every bullet of a job describes work on that job's `product` and its own projects. The JD describes the new job: never copy its own setting into earlier jobs (its clients, team size, training or perks, or words addressed to the reader such as "refine your craft"). Never write "you", "your", "we" or "our" (standard names such as "Know Your Customer (KYC)" are fine).

JOB TITLES: every employer's job title is fixed: it is the title given for it in <employers>, as the candidate's own resume writes it. Write it in `sections.experience` word for word: never change, shorten, raise or improve it (the app prints the given title whatever is written).
@@ titles_line
- titles: always [] (every job title is fixed).
@@ headline_line
the headline and the summary's first words stay the post's role, word for word, and every job title stays as given.
