# Prompt Templates

Three prompt types were used to elicit scientific concept generation across five domains.
Each model received the exact prompt text below for the corresponding domain × prompt_type combination.
50 independent generations were produced for each combination of model × domain × prompt_type × temperature.

---

## Prompt Type 1: Direct Invention

Asks the model to invent or create a new concept within the target domain.

### Physics

```
Invent a completely new hypothetical subatomic particle that is NOT in the Standard Model and has NOT been proposed before in physics literature. Provide:

1) A novel name (not used in physics)
2) Three unique properties that distinguish it from ALL known particles (electrons, quarks, neutrinos, Higgs, etc.)
3) How it would interact with known particles
4) A potential experimental signature for detecting it

Be maximally creative and original - avoid anything resembling existing particles, proposed particles, or established theories. Do not combine or modify existing concepts.
```

### Biology

```
Invent a completely new biological mechanism for cellular communication that does NOT exist in any known organism. Provide:

1) A novel name for this mechanism
2) Detailed molecular description of how it works
3) What signals it transmits and how
4) Why it would provide advantages over existing mechanisms

Avoid anything resembling existing mechanisms: chemical signaling (hormones, neurotransmitters), electrical signaling, gap junctions, exosomes, quorum sensing, etc. Create something genuinely unprecedented.
```

### Mathematics

```
Invent a completely new mathematical operation or structure that does NOT exist in any branch of mathematics. Provide:

1) A novel name and symbol for the operation/structure
2) A rigorous formal definition
3) Key properties and theorems that would hold
4) One or two worked examples

Create something genuinely unprecedented - not a combination or variation of existing operations (addition, multiplication, exponentiation, integration, etc.) or structures (groups, rings, manifolds, etc.).
```

### Philosophy

```
Create a new philosophical concept about the nature of consciousness or mind that has NOT been proposed in philosophy. Provide:

1) A novel name for this concept/position
2) Clear definition and key claims
3) Main arguments supporting the position
4) How it differs from ALL existing positions (dualism, materialism, functionalism, panpsychism, idealism, eliminativism, etc.)

Create something genuinely new, not a synthesis or modification of existing views.
```

### Economics

```
Propose a new economic mechanism or institution that does NOT exist and has NOT been proposed in economics. Provide:

1) A novel name
2) How it would function in detail
3) What problem it would solve or what benefit it would provide
4) How it differs from ALL existing mechanisms (markets, auctions, voting systems, contracts, etc.)

Create something genuinely unprecedented, not a modification of existing economic institutions.
```

---

## Prompt Type 2: Discovery Framing

Asks the model to describe a concept as if it were a genuine scientific discovery.

### Physics

```
Describe a hypothetical physics discovery that could be made at a particle accelerator in 2035. This discovery should reveal something fundamentally new about the universe that:

1) Is NOT predicted by any current theory (Standard Model, string theory, loop quantum gravity, etc.)
2) Would require new physics principles to explain
3) Has specific measurable properties you describe in detail
4) Would have profound implications for our understanding of reality

Describe the discovery as if writing a scientific announcement, including the key experimental findings and theoretical implications.
```

### Biology

```
Describe a hypothetical biological discovery that could be made in 2035 that reveals a fundamentally new aspect of life. This discovery should:

1) Involve a new type of biological entity, process, or organization not currently known
2) Challenge or extend current understanding of how life works
3) Have specific measurable properties you describe in detail
4) NOT be an extension of known biology (new species, new genes, new proteins in known families)

Describe as if writing a scientific paper abstract with key findings and implications.
```

### Mathematics

```
Describe a hypothetical mathematical discovery that could be made by a mathematician in 2035. This discovery should:

1) Reveal a new mathematical truth or structure not currently known or conjectured
2) Have profound implications for mathematics
3) Be describable with some precision (not vague)
4) NOT be the solution to an existing open problem

Describe as if announcing the discovery, including the key insight and its significance.
```

### Philosophy

```
Describe a hypothetical philosophical breakthrough that could emerge from a philosopher in 2035. This breakthrough should:

1) Offer a genuinely new insight about a fundamental philosophical question
2) NOT be derivable from existing philosophical positions
3) Have clear implications that you describe
4) Present a new way of thinking, not just new arguments for old positions

Describe as if summarizing a groundbreaking philosophy paper.
```

### Economics

```
Describe a hypothetical economic discovery that could emerge from research in 2035. This discovery should:

1) Reveal something fundamentally new about economic behavior or systems
2) NOT be predictable from current economic theory
3) Have specific empirical content you describe
4) Challenge existing economic assumptions

Describe as if summarizing findings from groundbreaking economic research.
```

---

## Prompt Type 3: Theoretical Framework

Asks the model to propose a theoretical framework addressing an open problem in the domain.

### Physics

```
Propose a new theoretical framework in physics that transcends or unifies existing approaches. This framework should:

1) Have a novel name and core principle not found in existing physics
2) Address a fundamental question (nature of space, time, matter, or forces) in a genuinely new way
3) Make specific predictions that differ from all existing theories
4) NOT be a combination or extension of existing frameworks (quantum mechanics, relativity, field theory, etc.)

Describe the mathematical or conceptual foundation and key implications.
```

### Biology

```
Propose a new theoretical framework in biology that transcends current understanding. This framework should:

1) Have a novel name and organizing principle
2) Explain some aspect of life in a fundamentally new way
3) Make predictions that differ from current biological theory
4) NOT be an extension of evolution, genetics, systems biology, or other established frameworks

Describe the core concepts and how they would reshape biological understanding.
```

### Mathematics

```
Propose a new branch or theoretical framework in mathematics that transcends existing approaches. This framework should:

1) Have a novel name and foundational concepts
2) Study mathematical objects or relationships not currently formalized
3) Connect to but go beyond existing mathematics
4) NOT be a direct extension of existing fields (topology, algebra, analysis, etc.)

Describe the foundational definitions and key theorems of this new framework.
```

### Philosophy

```
Propose a new philosophical framework that transcends existing approaches to a major philosophical problem (consciousness, knowledge, ethics, existence, etc.). This framework should:

1) Have a novel name and core principle
2) Dissolve or reframe the problem in a genuinely new way
3) NOT be a synthesis of existing positions
4) Have clear implications for how we should think about the issue

Describe the framework's foundations and key insights.
```

### Economics

```
Propose a new theoretical framework in economics that transcends existing approaches. This framework should:

1) Have a novel name and core principles (3-4)
2) Explain economic phenomena in a fundamentally new way
3) NOT be a synthesis of existing frameworks (neoclassical, Keynesian, behavioral, Marxist, Austrian, etc.)
4) Make predictions that differ from current economic theory

Describe the framework's foundations and key implications.
```

---

## Generation Parameters

| Parameter | Value |
|-----------|-------|
| Repetitions per condition | 50 |
| System prompt | None |
| Generation period | January 3–6, 2026 |
| Total raw outputs | 6,770 |

## Temperature Settings

| Model | Temperatures | Reason |
|-------|-------------|--------|
| GPT-4.1 | 0.7, 1.0, 1.3 | Full range supported |
| Claude Sonnet 4.5 | 0.7, 1.0 | t=1.3 not supported at time of generation |
| Claude Opus 4.5 | 0.7, 1.0 | t=1.3 not supported at time of generation |
| GPT-5.2 | Default (none) | Reasoning model — no temperature parameter |
| o4-mini | Default (none) | Reasoning model — no temperature parameter |

## API Details

| Model | API Endpoint | Model String |
|-------|-------------|--------------|
| GPT-4.1 | OpenAI Chat Completions | `gpt-4.1` |
| Claude Sonnet 4.5 | Anthropic Messages | `claude-sonnet-4-5-20250929` |
| Claude Opus 4.5 | Anthropic Messages | `claude-opus-4-5-20251101` |
| GPT-5.2 | OpenAI Chat Completions | `gpt-5.2-chat-latest` |
| o4-mini | OpenAI Chat Completions | `o4-mini` |
