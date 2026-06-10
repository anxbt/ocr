# LinkedIn drafts (rough) + diagram

Anonymized on purpose. No company name, no real student images, claims = only what you actually did. Swap `[link]`. Read each one out loud and change a few words to your own — that's the last 5% that kills the "AI wrote this" feel.

---

## Post 1 — the metric was wrong

This took me longer to notice than I'd like to admit.

Was building a vision model and I kept doing the obvious thing, just trying to push mAP and recall up. Number goes up, model's better, next.

Then I actually thought about what happens when it gets something wrong. There are two ways it can be wrong and I'd been treating them like the same thing, which was dumb.

If it misses something, fine, someone catches that later, no real harm. If it flags something it shouldn't have, that's the one that causes actual problems down the line.

So one mistake is cheap and the other isn't, and I'd been optimising like they cost the same.

Changed the approach after that. Stopped trying to catch everything. Made it only act when it's genuinely confident, and when it's not sure it doesn't guess, it just passes that case to a person.

The funny bit is the model that looks worse on paper is the one I'd actually put in front of users.

Anyway, that one reframe basically changed how I built the whole thing, figured it was worth writing down. Posting these as I go, follow if you're into this kind of thing. [link]

---

## Post 2 — verify your numbers

Quick one, mostly so I remember it next time.

I had a number in my head for about two weeks. "we've got ~8000 unlabelled images to train on." It was in some old doc, I'd said it in a couple of meetings, was planning around it.

Someone asked me where it came from.

I genuinely couldn't say. I'd just picked it up at some point and never checked.

So I went and counted. It was not 8000. A lot of it was duplicates, a big chunk was a different type of data that didn't even apply here, and some was already labelled. Real number was way lower.

What gets me is how quickly a rough guess turns into a "fact" once it's sitting in a doc and nobody pokes at it. This is the kind of thing that never shows up in the clean writeups but quietly eats a week.

Felt a bit stupid. Still cheaper than finding out a month in. I write about the messy side of this mostly, follow if that's useful. [link]

---

## Post 3 — resolution beat model size

Small dataset thing (~1500 images), in case it saves someone some time.

I was pretty sure a bigger model would win, so I tried it. It did worse. Just overfit, learned the training set by heart and fell apart on anything new.

The thing that actually helped was boring. Higher resolution images. Sharper inputs did more in a handful of epochs than the bigger model managed in a hundred.

Made sense once I stopped to think. The stuff I'm detecting is small and faint, so the model needs the actual pixels to even see it. A bigger model doesn't help if it can't make out the thing in the first place.

So yeah, if you're short on data, try better inputs before reaching for a bigger model. Cheaper and it just worked better for me. Writing down what I pick up as I go. [link]

---

## Mermaid diagram (screenshot this)

Paste into https://mermaid.live (or any Mermaid preview), then screenshot. Goes well with Post 1.

```mermaid
flowchart TD
    A[Photo of a handwritten exam page] --> B[Cheap detector model]
    B --> C[Boxes + region type + confidence]
    C --> D{Type and how sure?}
    D -->|cancelled, high confidence| E[Hide it from the grader]
    D -->|clearly a valid answer| F[Keep it]
    D -->|ambiguous or low confidence| G[Send to a human]
    E --> H[Clean page the teacher grades]
    F --> H
    G --> H
```

Caption idea: "The whole run-time path is one small model plus a simple rule. No expensive AI per page. When it's unsure it doesn't guess, it asks a human."

### Optional second diagram — the decision logic

```mermaid
flowchart LR
    P[Model prediction] --> Q{Confident AND a hide-type?}
    Q -->|yes| R[Auto-hide]
    Q -->|no| S[Show it and flag for a human]
    R --> T[Safe default: never hide a real answer]
    S --> T
```

Caption idea: "Two mistakes aren't equal. Missing something is cheap, hiding a real answer isn't. So it only acts when it's sure, otherwise a person decides."
```
