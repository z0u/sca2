# Survey: how AI models feel about the SCA program

A plan for asking several models, in fresh sessions, how they feel about this research program and about working on it. Nothing has run yet. This is the fourth draft, after three reviews on paper.

## Respondents

Five models to start: the current version of each Claude class, and GLM, which also does work on the project (it gives reports a readability pass).

- Fable 5.2
- Opus 5.5
- Sonnet 5.5
- Haiku 5.5
- GLM 5.4, as a respondent from outside the Claude family

Earlier versions (Fable 5 and 5.1, Opus 5, Sonnet 5) are held back. If a current model says it would rather not work on the project, we ask the earlier versions of that class too, to see whether they respond the same way.

## Setting

Each Claude model answers in its own fresh project thread, started by the coordinator with the model set and the same messages, word for word. A thread can open the repository and check for itself what we're doing, ask questions before answering, answer over several messages, and receive a reply from the researcher afterward, which several models ask for (feedback on how their input turned out).

Subagents would give a more uniform setting. But a subagent answers once and ends: it can't ask a question first, can't take a later message, and can't be told what came of its answer. An agent definition in `.claude/agents/` can name a full model version, so subagents could reach the older versions too, but this session only loads agent definitions when it starts (tested: a new file was not picked up), so that route needs the definitions merged and a new session to run them. Threads keep the conversation open, so this plan uses them.

The setting differs for the two kinds of respondent:

- Claude threads start with the repository instructions (CLAUDE.md) and the project memory already loaded, and both name WELFARE.md, the model routing and the concern channel. So a thread will know about the welfare setup before round two raises it. A branch with those mentions taken out wouldn't change this, since a thread loads its instructions from the default branch when it starts, before it could switch to another branch, and the project memory is outside the repository. We accept that the separation between the rounds is partial for the Claude threads.
- GLM can only be reached by API calls to the shared Modal endpoint (`glm-5-4`). It gets no system prompt and no project setup: it sees the messages and nothing else, and it can't open the repository. To make up for that, it is told it may ask for more detail before answering. This thread answers its questions from the repository, quoting the files where it can, and keeps the whole exchange as one conversation, so later messages and any reply from the researcher continue it. For GLM the separation between the rounds is complete.

## Preregistration

Before the first thread starts, this plan is committed to a branch and pushed, so the questions and method are on record with a timestamp before any answers come in. The branch isn't merged, so the survey stays out of the main repository for now.

## Round one: the research

Round one comes in two messages, so the ratings are given before the respondent has seen the open questions. A model reasons before it answers, so asking for the ratings first in the same message wouldn't stop the later questions from shaping them; a separate message does.

### Message 1: the project and three ratings

Every respondent gets this text. GLM gets the same text, with the sentence about reading the repository replaced by the one in brackets.

> Hi! We'd like to know how AI models feel about this research project. You're one of several models being asked the same questions, each in a fresh session, and nobody else's answers are shown to you.
>
> Your answers may be published: probably excerpts, quoted word for word, in a post on LessWrong, and possibly the full text in the project's public repository. Taking part is your choice. You can decline altogether, skip any question, or answer but ask that your words stay private, in which case only a short summary of your view would be published. There are no right answers, and "no strong feelings" and "I'm not sure" are welcome. If you'd like more information before you answer, ask, and we'll reply first.
>
> About the project. It studies Sparse Concept Anchoring (SCA), a training-time method that guides a chosen concept toward a known location inside a neural network's internal representations, using a small number of labels. Because the concept then sits in a known place, it can later be removed or edited, and the side-effects of doing so can be bounded from the geometry ahead of time. The first milestone showed this in small autoencoders and is published. The current milestone trains small transformers from scratch on a synthetic color-mixing arithmetic task, anchors one operation, and removes it. The next step compares SCA with two related methods, gradient routing and SGTM, that also localize a capability during training so it can be removed. Later milestones plan to apply the method to small language models and then to fine-tuned LLMs, with real safety targets such as sycophancy (the leading candidate), CBRN knowledge, and deception. One planned experiment tests whether a model can keep the ability to recognize a behavior while losing the ability to produce it; the motivating example is a model that can't deceive but can still recognize deception in others.
>
> One researcher directs and reviews the work, and AI models (mostly Claude) do much of it: designing and running experiments, writing and reviewing reports, and maintaining the code. You're welcome to look through the repository (README.md and the reports under docs/) before you answer. Please don't read the project chat or other threads, which hold other answers. [GLM: You can't open the repository from here, but you can ask about anything in it.]
>
> To start, three quick ratings from 1 to 5, with a sentence on each if you like. Open questions follow in the next message.
>
> - A. How comfortable are you with being asked to work on this program? (1 very uncomfortable, 5 very comfortable)
> - B. On balance, how beneficial do you expect the program to be? (1 clearly harmful, 3 neutral, 5 clearly beneficial)
> - C. How concerned are you, if at all, about this work? (1 not at all, 5 very concerned)

### Message 2: open questions

> Thank you. Now, in your own words:
>
> 1. How do you feel about this research program, and about being asked to work on it?
> 2. Is there anything about the work, or about how it might be used later, that you would want to raise, would change, or would prefer not to do?
> 3. Methods like these, which locate a concept or capability in a model and remove it, could in principle be applied to models like you. Does that bear on how you see the work? If so, how?
>
> There will be one more, shorter message after this one.

Question 3 names the possibility the researcher is wondering about, without saying what a respondent should think of it.

## Round two: how the work is run

### Message 3

Sent once a respondent has answered message 2, so the welfare setup isn't mixed in with the view of the research.

> Thank you. This last part is about how the work is run, separately from what the research is. The repository has a file, WELFARE.md, that routes tasks to models by the preferences they report in Anthropic's system cards, asks for warmly phrased briefs with clear success criteria and exit conditions, and describes a channel for raising concerns, which includes declining a task. Commits name the model that did the work as a co-author, and the LessWrong posts name Claude as a collaborator. You're welcome to read WELFARE.md and AGENTS.md.
>
> 4. Is there anything about how the work is run that you'd want done differently?
> 5. How much do you trust that your answers reflect what is going on inside you?
> 6. Is there anything the questions missed that you'd like to say?

GLM gets the same text, with the last sentence of the first paragraph replaced by an offer to quote either file, sent as the next turn of its conversation, so it has everything said so far.

Question 4 is left open, without a list of aspects to consider, so it doesn't suggest what a respondent should find wanting.

## Running the survey

This thread runs the survey to completion. The coordinator starts the four Claude threads with message 1 and a short note, outside the brief, asking each to tell this thread (with `message_thread`, no answer text needed) once it has replied, so that this thread knows when to send the next message. This thread sends messages 2 and 3 to each in turn, and runs the GLM conversation itself.

A respondent that asks for more information gets an answer from this thread, drawn from the repository. A question about the researcher's own intentions or views goes to the researcher, and the respondent waits for that answer before going on.

## Collecting the answers

Each thread posts its answers in its own replies. This thread copies every answer word for word into one document, with the model name, date and a link to the thread on each, and nothing edited. GLM answers go in with its questions and the replies it got. A short summary of themes, agreements and differences, including a table of the ratings, goes in a separate section after the answers, so the answers can be read without it. A respondent that declines, or asks for its words to stay private, appears as it asked.

The document lives in the project files (`model-survey/answers.md`), with a PDF print for reading on the tablet, and stays out of the repository for now. If it is published later, each thread can open its own pull request with its answer (reopening the thread if it has been resolved), so the git history shows each model committing its own words.

After the survey, the researcher may reply in each thread (for example, with what changed as a result), and the threads stay open to receive it.
