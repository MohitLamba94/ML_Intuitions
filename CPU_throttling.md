# CPU Bursts, Throttling and Saturation: How a Captioning Pipeline Really Runs

On 4 November 2026 we started captioning about 127,000 pairs of videos with a large AI model. While it ran, four questions came up:

1. Why did one computer's CPU jump between "completely busy" and "doing nothing"?
2. What is CPU *throttling*?
3. Why would a bigger "batch size" **not** make it faster?
4. What do we actually gain by adding another GPU machine?

This note answers them from the ground up. It starts with what the pipeline does and what words like *request*, *in flight* and *lane* mean, and only then gets to the one equation (Little's law) and the one idea (the bottleneck) that explain all four answers. Every number comes from that run; the last section lists them.

## Table of Contents

- [1. The basics: what the pipeline does](#1-the-basics-what-the-pipeline-does)
  - [1.1 The job: one pair in, one caption out](#11-the-job-one-pair-in-one-caption-out)
  - [1.2 Two computers: the router and the GPU server](#12-two-computers-the-router-and-the-gpu-server)
  - [1.3 Request, answer, model call](#13-request-answer-model-call)
  - [1.4 The life of one pair](#14-the-life-of-one-pair)
- [2. Doing many pairs at once](#2-doing-many-pairs-at-once)
  - [2.1 One at a time is far too slow](#21-one-at-a-time-is-far-too-slow)
  - [2.2 "In flight"](#22-in-flight)
  - [2.3 The window: always 32 in flight](#23-the-window-always-32-in-flight)
  - [2.4 Lanes and shards](#24-lanes-and-shards)
- [3. Measuring speed: throughput and latency](#3-measuring-speed-throughput-and-latency)
- [4. Little's law: the one equation behind all of this](#4-littles-law-the-one-equation-behind-all-of-this)
  - [4.1 The law, with a restaurant](#41-the-law-with-a-restaurant)
  - [4.2 Applying it to our pipeline](#42-applying-it-to-our-pipeline)
- [5. The GPU server is full](#5-the-gpu-server-is-full)
  - [5.1 The evidence: calls 10x slower than alone](#51-the-evidence-calls-10x-slower-than-alone)
  - [5.2 What "full" means inside the server](#52-what-full-means-inside-the-server)
- [6. Why a bigger window ("batch size") does not help](#6-why-a-bigger-window-batch-size-does-not-help)
  - [6.1 Two limits and the knee](#61-two-limits-and-the-knee)
  - [6.2 What 48 instead of 32 would do](#62-what-48-instead-of-32-would-do)
  - [6.3 Two lanes per server: the same thing in disguise](#63-two-lanes-per-server-the-same-thing-in-disguise)
  - [6.4 What would make a server faster](#64-what-would-make-a-server-faster)
- [7. The router's CPU: cores and core-seconds](#7-the-routers-cpu-cores-and-core-seconds)
- [8. Why the CPU comes in bursts](#8-why-the-cpu-comes-in-bursts)
- [9. Throttling](#9-throttling)
  - [9.1 Containers: a job gets a share of a big machine](#91-containers-a-job-gets-a-share-of-a-big-machine)
  - [9.2 The CPU allowance and what throttling is](#92-the-cpu-allowance-and-what-throttling-is)
  - [9.3 CPU pressure: waiting for a core, which is not throttling](#93-cpu-pressure-waiting-for-a-core-which-is-not-throttling)
  - [9.4 How the router avoids throttling](#94-how-the-router-avoids-throttling)
- [10. The bottleneck: what adding servers buys](#10-the-bottleneck-what-adding-servers-buys)
- [11. Glossary](#11-glossary)
- [12. The measured numbers](#12-the-measured-numbers)

## 1. The basics: what the pipeline does

### 1.1 The job: one pair in, one caption out

The data is about 127,000 **pairs** of short videos (12.5 s each, rendered by a game engine). In each pair, the two videos show the same room, filmed by a camera moving along two different paths: for example, in the first video (the *source*) the camera circles the room, and in the second (the *target*) it slowly pulls back. For each pair we want a **caption**: a paragraph of text describing how the camera move changed and what the target camera sees.

The caption is written by an AI **model** that can look at pictures and write text (a *vision-language model*, here Qwen3.5 with 397 billion parameters). The model can't watch a video directly in this setup, so for each video we pick 8 still pictures (*frames*) and show the model those 16 pictures plus written instructions.

### 1.2 Two computers: the router and the GPU server

Two kinds of computer share the work, because the work comes in two very different kinds:

- **Preparing the pictures** needs ordinary processors (*CPUs*). For each pair: download the two videos from cloud storage (S3), about 117 MB together; decode them (turn the compressed video file into actual pictures); pick 8 frames from each; shrink them from 4K to 1080p; save them as JPEG images. A computer with only CPUs does this. We call it the **router**, because it also routes the work to the model, as described below. It has 80 CPU *cores* (independent workers; section 7 explains them).
- **Running the model** needs graphics processors (*GPUs*), because the model is huge. The model sits on a computer with 8 H100 GPUs, under a program called **vLLM** whose only job is to receive questions for the model and send back its answers. We call this computer a **GPU server** (or just *server*). We have two or three of them.

Why split it this way? Decoding video doesn't need GPUs, and GPUs are expensive. One CPU machine can prepare pictures for several GPU servers.

![The router prepares, the GPU servers run the model](assets/cpu_throttling_pipeline.jpg)

### 1.3 Request, answer, model call

The router and a GPU server are different computers connected by a network. The router talks to the server the way your browser talks to a website:

- A **request** is one message from the router to the server. For us: "here are 16 pictures and these instructions; please write the caption." One request per pair. It's big: about 36,000 *tokens* (the model's unit of input; pictures are cut into small patches, and each patch becomes a token), of which about 32,900 are the pictures.
- The **answer** (or *response*) is the message the server sends back: the caption, about 300 tokens of text.
- A **model call** is the whole exchange: send the request, then **wait** until the answer comes back. During the wait, the part of the router's program handling that pair does nothing; it can't save the caption before it has the caption.
- The **call time** is how long that takes, from sending the request to receiving the answer.

So "until its answer is back" just means: until the server has finished writing this pair's caption and sent it to the router.

### 1.4 The life of one pair

Put together, one pair goes through two phases:

![The life of one pair](assets/cpu_throttling_life.jpg)

1. **Prepared on the router** (orange): download, decode, pick and shrink frames, build the request. About 21 s from start to finish. (Section 4.2 shows where this number comes from.)
2. **Waiting for the model** (blue): the request is at the server, and the router waits for the answer. During the run this took about **43 s**.

Then the router saves the caption and the pair is done.

The bottom bar holds a surprise: when the server has **nothing else to do**, the same call takes only **4.5 s**. The 43 s during the run is mostly **waiting in line** behind other pairs' requests. That difference is the key to the rest of the note.

## 2. Doing many pairs at once

### 2.1 One at a time is far too slow

Suppose the router did one pair at a time: prepare it, send it, wait for the answer, save it, start the next. Each pair would take about 21 + 4.5 ≈ 25.5 s (the server would be idle, so calls would be quick), which is about 2.4 pairs a minute. 127,000 pairs would take **five weeks**.

Worse, both computers would be idle most of the time: while the router prepares a pair, the GPU server does nothing; while the server works on it, the router's 80 cores do nothing. The fix is to work on many pairs at the same time, so that while some are being prepared, others are waiting at the server.

### 2.2 "In flight"

A pair is **in flight** when it has been **started but not finished**: it is somewhere between "the router began downloading it" and "the caption is saved". It may be in the orange phase (being prepared) or the blue phase (waiting for the model).

The phrase comes from aviation: a plane is "in flight" from take-off until landing. If an airport says "at most 32 of our planes in the air at once", a new plane may only take off when one lands. Same idea here: "32 pairs in flight" means 32 pairs have been started and are not yet done.

### 2.3 The window: always 32 in flight

The pipeline keeps **exactly 32 pairs in flight** at all times. The rule is simple:

- at the start, begin 32 pairs;
- **the moment any one pair finishes, begin the next one**.

That limit of 32 is called the **window** (the pipeline's code calls it a *sliding window*, and our settings call it `batch_size`). We'll write it as $N$, so $N = 32$.

Here is what that looks like with a window of 4 instead of 32, so the picture stays readable. Each row is a *slot*; as soon as one pair finishes in a slot, the next pair starts in it:

![A window of 4 pairs over time](assets/cpu_throttling_window.jpg)

At any moment, like the dashed line, there are exactly 4 pairs in flight: some orange (being prepared on the router), some blue (waiting at the server). With 32, it's the same picture with 32 rows.

Note what the window is **not**: it is not "prepare 32, send all 32 together, wait for all 32". Each pair moves on its own; the window only caps how many are in progress at once. (A restaurant with 32 tables works the same way: a new party is seated whenever one leaves, not in groups of 32.)

### 2.4 Lanes and shards

- A **lane** is one window connected to one GPU server: a stream of 32 pairs in flight whose requests all go to that server. With two servers, the router runs two lanes, each with its own 32 pairs in flight, so 64 pairs in flight in total, 32 per server. Think of checkout lanes in a supermarket: each lane has its own line and its own cashier (here, the GPU server).
- A **shard** is a list of 200 pairs that a lane works through in one go. When it's done, the lane saves its results to cloud storage and starts the next 200. Why chunks? If anything crashes, at most one shard's work is lost, and the run can restart from where it stopped. It matters for one detail later: when a shard starts, all 32 slots start **at the same moment**.

## 3. Measuring speed: throughput and latency

Two different things are both loosely called "speed", and keeping them apart is essential:

- **Throughput** is how many pairs get **finished per unit of time**: "30 pairs per minute". It decides when the whole job is done. We write it $X$.
- **Latency** is how long **one** pair (or one model call) takes: "43 s per call". It's what a single pair experiences.

They can move independently. A restaurant kitchen that serves 30 dishes an hour can make each customer wait 20 minutes or 2 hours; it still serves 30 dishes an hour. In section 6 this is exactly what happens: a bigger window makes the latency worse while the throughput doesn't move.

## 4. Little's law: the one equation behind all of this

### 4.1 The law, with a restaurant

A restaurant serves 2 customers a minute, and each customer stays 10 minutes. How many customers are inside at any moment? About 20: the people inside now are the ones who came in during the last 10 minutes, and 2 came in each minute. That reasoning is **Little's law**:

$$
L = X \cdot T
$$

- $L$ is the average **number of items inside** a system (customers in the restaurant; pairs in flight);
- $X$ is the **throughput**: items finishing per unit of time (customers leaving per minute); in a steady state that also equals items arriving;
- $T$ is the average **time one item spends inside** (how long a customer stays).

Its power is that it doesn't care what happens inside: queues, order of service, parallel cooks. It holds for any system in a steady state, and you can draw the "system" boundary wherever you like.

### 4.2 Applying it to our pipeline

**Boundary 1: the whole lane.** Inside are the $N = 32$ pairs in flight. The lane finishes $X \approx 0.5$ pairs per second (that's 30 per minute, measured). So each pair spends

$$
T = \frac{N}{X} = \frac{32}{0.5\ \text{per s}} = 64\ \text{s}
$$

in the lane, from start to finish. We measured the model call at $W \approx 43$ s; $W$ is the call time (time from sending the request to getting the answer). So the rest of the pair's life, which we call $P$ (the time spent on the router side: download, frames, saving), is

$$
P = T - W \approx 64 - 43 = 21\ \text{s}
$$

That's where the 21 s in the "life of one pair" figure comes from.

**Boundary 2: just the GPU server.** Inside are the requests the server is currently working on or holding in its line. It finishes $X \approx 0.5$ per second, and each spends $W \approx 43$ s there. So on average it holds

$$
L_{\text{server}} = X \cdot W \approx 0.5 \times 43 \approx 21.5\ \text{requests}
$$

So of the 32 pairs in flight, on average about 21.5 are at the server (blue) and about 10.5 are being prepared on the router (orange). Two measurements and one law tell us how the work is split.

## 5. The GPU server is full

### 5.1 The evidence: calls 10x slower than alone

Alone, a call takes $S_0 \approx 4.5$ s ($S_0$: the call time on an idle server). During the run it takes $W \approx 43$ s. The model's work for one request hasn't changed, so the extra 38 s can only be waiting: the request shares the server with about 20 others.

Now a thought experiment. If the server could keep up, calls would stay near 4.5 s, each pair would spend about $P + S_0 \approx 25.5$ s in the lane, and by Little's law the lane would finish $N / 25.5 \approx 1.25$ pairs per second, 75 a minute. We get 30 a minute. So the server cannot finish requests faster than about **one every 2 seconds**, however many we send it. That maximum rate is the server's **capacity**, written $\mu$ (the Greek letter "mu"):

$$
\mu \approx 0.5\ \text{requests per second} \approx 30\ \text{per minute}
$$

Two more observations agree:
- **Both servers** run at the same 28–30 pairs per minute, although they are different kinds of Pluto job (one guaranteed, one that can be interrupted) on identical hardware.
- **In a 20-pair test,** 20 requests sent over about 31 s finished within 38 s: again about one every 2 seconds.

### 5.2 What "full" means inside the server

vLLM doesn't answer one request, then the next. It runs **all the requests it holds through the model together**, advancing each a little at every step (this is called *continuous batching*). Doing them together is much more efficient than one by one; that's why the capacity, one every 2 s, beats one request alone, 4.5 s.

But the 8 GPUs can only process so many tokens per second: here about $0.5 \times 36{,}000 = 18{,}000$ input tokens per second, mostly picture tokens. Once the server holds enough requests to keep its GPUs completely busy (it takes only a handful), adding more requests doesn't make the GPUs faster. The server shares the same total speed among more requests, so **each one takes longer**.

A simple picture: a pizza oven that bakes 30 pizzas an hour, all in it together. Put 20 pizzas in and each is ready in about 40 minutes; put 30 in and each takes an hour. The oven still produces 30 pizzas an hour. A server in this state is called **saturated**.

## 6. Why a bigger window ("batch size") does not help

### 6.1 Two limits and the knee

The lane's throughput hits whichever of two limits is lower:

$$
X(N) \le \min\left( \frac{N}{P + S_0},\ \mu \right)
$$

- **The first limit, $N/(P + S_0)$, is "too few pairs in flight".** Even if every call took only its idle time $S_0$, each pair would still spend $P + S_0 \approx 25.5$ s in the lane, so $N$ pairs in flight finish at most $N / 25.5$ per second (Little's law again). With a small window, this is the limit, and a bigger window helps in proportion.
- **The second limit, $\mu$, is "the server is full".** No window size can push it past its capacity.

The two lines meet at the **knee**:

$$
N^{*} = \mu \cdot (P + S_0) \approx 0.5 \times 25.5 \approx 13
$$

Below about 13 pairs in flight, more pairs means more throughput. Above 13, more pairs means **only more waiting**. Our window of 32 is far above the knee.

![Throughput and call time versus window size](assets/cpu_throttling_knee.jpg)

Above the knee the throughput is stuck at $\mu$, so Little's law on the lane, $N = \mu \cdot (P + W)$, predicts the call time instead:

$$
W(N) \approx \frac{N}{\mu} - P
$$

For $N = 32$: $32 / 0.5 - 21 = 43$ s, which is what we measured. (That match is built in, since $P$ came from the same law; the useful part is the prediction for other window sizes.)

### 6.2 What 48 instead of 32 would do

For $N = 48$: $W \approx 48 / 0.5 - 21 = 75$ s, and the throughput stays at about 30 per minute. Every call would wait 75 s instead of 43 s for the same result. It would also cost the router more: more pairs being prepared at the same moment (bigger bursts, section 8), more memory and more temporary video files on disk.

We tested this in October on a different dataset: going from 32 to 64 in flight made calls take 81–116 s instead of about 38 s, the server reported 24–26 requests waiting in line, and the speed didn't change (8.9 pairs/min against 8.4–8.7).

### 6.3 Two lanes per server: the same thing in disguise

Two lanes on one server means two windows of 32 sending to it: 64 in flight on one server. By 6.2, that only doubles the wait. (An earlier suggestion during the run, to try two lanes per server, was wrong for exactly this reason.)

### 6.4 What would make a server faster

Only things that raise its capacity $\mu$:
- **Faster GPUs** (for example B200 instead of H100), or a different setup of the model on the server.
- **Smaller requests.** Most of the 36,000 tokens are pictures. Frames at 720p instead of 1080p have about 44% of the pixels, so far fewer picture tokens. The server should then manage noticeably more requests per second. That's an expectation, not a measurement, and the model would see less detail, so caption quality would need checking again.

Or simply **more servers**: section 10.

## 7. The router's CPU: cores and core-seconds

A **core** is one independent worker inside a CPU: at any instant it runs one piece of work (one *thread*). An 80-core machine can do 80 things at the same instant. Decoding a video can use several cores at once.

The natural unit of CPU work is the **core-second**: one core busy for one second. A job of 51 core-seconds can be done by one core in 51 s, by 51 cores in 1 s, or anything in between.

Preparing one pair costs about $c \approx 51$ core-seconds ($c$: CPU work per pair). Most of it is decoding 4K video: to pick 8 frames spread over a 12.5 s video, the decoder has to decode every frame up to the last one it needs, about 260 frames of 4K per video, two videos per pair.

To finish $X$ pairs per second, the router therefore needs on average

$$
\text{cores busy} = X \cdot c
$$

(Little's law once more: the "items inside" are units of CPU work in progress.) With two servers at about 0.5 pairs per second each, $X \approx 1$ pair per second, so about 51 cores are busy on average.

The caption work may use at most $B = 78$ of the router's cores ($B$: the router's core budget; 2 are kept free for the system, as section 9.4 explains). So the most the router can prepare is

$$
X_{\text{router}} = \frac{B}{c} = \frac{78}{51} \approx 1.5\ \text{pairs per second} \approx 92\ \text{per minute}
$$

That's about three servers' worth.

## 8. Why the CPU comes in bursts

On average about 51 cores are busy. Yet one check of the router showed **77** busy cores, and another a few minutes later showed **0**. Both are right, because the work comes in bursts:

1. When a shard starts, all 32 slots start **at the same moment**. 32 pairs to download and decode at once is far more than 78 cores can do instantly, so the router runs flat out.
2. About 20 seconds later they are all prepared and sent. Now all 32 are waiting for the model, and the router has almost nothing to do.
3. Because they reached the server together, and the server shares its speed equally among them, they also get their answers at about the same time, about 43 s later.
4. Then 32 new pairs start together, and it repeats.

The pairs stay roughly in step, like a group of cars that left a traffic light together and keep driving as a group.

![Simulated CPU and GPU load for one lane](assets/cpu_throttling_bursts.jpg)

This is a small simulation of one lane working through one shard, using only the measured numbers above (CPU work per pair, the 78-core budget, the idle call time, the server's capacity). Without any tuning it gives about 28 pairs per minute and about 22 requests at the server on average, which is what the real run shows. It also shows:

- **The router** jumps to all 78 cores, then idles; on average about 21 cores for one lane.
- **The server side** is the mirror image: full while the router idles, briefly emptying between groups.
- **The groups slowly spread out,** as small differences between pairs add up, so later bursts are lower and wider.
- **Each new shard puts them back in step.** At the end of a shard no new pairs start, so the window empties and the server is briefly under-used. That's one reason real shards run at 28–30 pairs per minute, not a steady 30.

With two lanes there are two independent groups; sometimes their bursts overlap, sometimes they don't. So a 10-second look at the CPU says almost nothing about the average. To measure the router's load, add up its CPU time over a whole shard.

## 9. Throttling

### 9.1 Containers: a job gets a share of a big machine

Our router isn't a whole computer of its own. Like every job on Pluto (Adobe's GPU cluster), it runs inside a **container**: a fenced-off area on a bigger physical machine that may host several jobs. Linux enforces the fence with a feature called **cgroups** (*control groups*), which limits how much CPU and memory each container may use.

A common trap: tools such as `nproc` or `top` report the **whole physical machine**, not the container's share. On a test router earlier in this project, `nproc` said 192 CPUs while the container was allowed 14. A program that starts one worker per reported CPU would start 14 times too many workers there.

### 9.2 The CPU allowance and what throttling is

The container's CPU limit is written in the file `/sys/fs/cgroup/cpu.max` as two numbers. On our router: `8000000 100000`. Both are in microseconds, and they mean:

> In every **period** of 100,000 µs (0.1 s), all of the container's work together may use at most **8,000,000 µs (8 s) of CPU time**.

8 s of CPU time per 0.1 s of real time is 80 cores' worth, hence "80 cores". It's a **time allowance**, not 80 particular cores: the work may run on any of the machine's CPUs, as long as the total stays within the allowance.

What if the work uses up the allowance early? Take a container allowed 14 cores (1.4 s per 0.1 s period) running 40 busy workers on a big machine. The 40 workers use 1.4 s of CPU time in 35 ms. Then the system **pauses every worker in the container** until the next period begins, 65 ms later. That pause is **throttling**:

![Throttling: the allowance runs out early, then everything pauses](assets/cpu_throttling_cfs.jpg)

Think of a prepaid phone card that is refilled with 8 seconds of talk time every 0.1 s. Spend it all in 0.04 s and you're cut off until the next refill.

Why it hurts more than the average suggests:
- **The pause stops everything,** including downloads and the code that sends requests and receives answers, and it happens 10 times a second. On average the job looks "at its limit", but every worker stalls over and over.
- **A 14-core test router was throttled in 98% of all periods** while captioning in October. That's also why the camera trial on such a router managed only about 14 pairs per minute, and why the full run moved to an 80-core machine.

Linux counts it in `/sys/fs/cgroup/cpu.stat`: `nr_periods` (periods so far), `nr_throttled` (periods in which the container was paused) and `throttled_usec` (total pause time). On our 80-core router, `nr_throttled` has stayed at **0**.

### 9.3 CPU pressure: waiting for a core, which is not throttling

A different number, `/sys/fs/cgroup/cpu.pressure`, measures **CPU pressure**. A line like `some avg10=29.35 avg60=20.80` means: over the last 10 s (or 60 s), during 29% (or 21%) of the time **at least one worker was ready to work but had to wait for a free core**.

That's ordinary queueing for cores, not a forced pause. During a burst, more decoding workers want to run than there are cores the caption work may use, so some wait their turn, like people waiting for a free desk. Our router showed 29–40% pressure with no throttling at all. Pressure only matters if it slows the whole job, and here it doesn't: the GPU servers set the pace, so a decoding worker waiting a moment during a burst costs nothing.

### 9.4 How the router avoids throttling

The run starts the caption work with two settings:

- **`taskset`**, restricted to the first 78 CPUs. The caption work may only run on those 78 CPUs, so at any instant it uses at most 78 cores. In a 0.1 s period that's at most 7.8 s of CPU time, less than the 8 s allowance, so it can never run out early and is never throttled. The 2 cores left over keep room for the system and the router's own bookkeeping.
- **`nice -n 19`**, the lowest scheduling priority. It matters when the same machine also runs a GPU server: then the caption work gets 26 fewer cores (its budget is the allowance minus 26), and the low priority makes the server's program win any contest for CPU. On our CPU-only router it changes little.

## 10. The bottleneck: what adding servers buys

The pipeline is a chain of stages, and **a chain moves at the speed of its slowest stage**, called the **bottleneck**. Here there are two candidates:

- **The GPU servers:** about 30 pairs per minute each, so $30k$ for $k$ servers;
- **The router:** about 92 pairs per minute (section 7), however many servers there are.

$$
X_{\text{total}} \approx \min(30\,k,\ 92)\ \text{pairs per minute}
$$

![Throughput versus number of servers](assets/cpu_throttling_scaling.jpg)

| Change | What happens | Why |
| --- | --- | --- |
| Window 32 → 48 | no faster; calls take about 75 s instead of 43 s | each server is already full (section 6) |
| Two lanes per server | no faster; calls take about twice as long | 64 in flight on one full server (section 6.3) |
| A 3rd server | about +30 pairs per minute, to 85–90 | the servers were the bottleneck; now the router is at its limit (section 7) |
| A 4th server | almost nothing | the router (about 92 per minute) is now the bottleneck |
| A bigger router | lets a 4th server count | raises the router's limit |
| Smaller pictures (720p) | more per server | raises each server's capacity (section 6.4), but the model sees less detail |

Measured: one server gave 30.4 pairs per minute; two gave 55–59, a little under 60 because of the start and end of each shard (section 8).

The general lesson, far beyond this pipeline: **find the bottleneck before tuning anything.** Speeding up a stage that isn't the bottleneck changes nothing, and pushing more work into a full stage only adds waiting.

## 11. Glossary

**The pipeline**
- **Pair:** the two videos (source and target) that get one caption.
- **Router:** the CPU-only machine that prepares pairs and sends them to the servers.
- **GPU server:** a machine with 8 GPUs running the model under vLLM.
- **Request:** one message to the server: 16 pictures plus instructions.
- **Answer / response:** the server's reply: the caption.
- **Model call:** sending a request and waiting for its answer.
- **In flight:** started but not yet finished.
- **Window ($N$):** the most pairs in flight in one lane; a new pair starts whenever one finishes. 32 in this run (`batch_size`).
- **Lane:** one window sending to one GPU server.
- **Shard:** a list of 200 pairs that a lane works through in one go.

**Speed**
- **Throughput ($X$):** pairs finished per unit of time.
- **Latency:** time for one pair or one call.
- **Call time ($W$):** latency of one model call during the run, about 43 s.
- **Idle call time ($S_0$):** the same on an otherwise idle server, about 4.5 s.
- **Router time per pair ($P$):** everything except the model call, about 21 s.
- **Little's law ($L = X \cdot T$):** items inside = throughput × time each spends inside.
- **Capacity ($\mu$):** the most requests per second a server can finish, about 0.5.
- **Saturated:** working at capacity; more load only lengthens the line.
- **Knee ($N^{*}$):** the window size beyond which throughput stops rising and only waiting grows, about 13 here.
- **Continuous batching:** vLLM running many requests through the model together.
- **Bottleneck:** the slowest stage, which sets the pace of the whole chain.

**CPU**
- **Core:** one independent worker inside a CPU.
- **Thread:** one piece of work a core can run.
- **Core-second ($c$ per pair):** one core busy for one second; one pair costs about 51.
- **Core budget ($B$):** cores the caption work may use, 78.
- **Container / cgroup:** a job's fenced-off share of a bigger machine, and the Linux feature that enforces it.
- **CPU allowance (`cpu.max`):** CPU time allowed per 0.1 s period: 8 s here, which is 80 cores' worth.
- **Throttling:** the container paused until the next period because it used its allowance early.
- **CPU pressure:** the share of time some worker waited for a free core; contention, not a pause.
- **`taskset`:** restricting work to particular CPUs.
- **`nice`:** scheduling priority; 19 is the lowest.

## 12. The measured numbers

| Number | Value | Where it came from |
| --- | --- | --- |
| Call time, idle server ($S_0$) | 4.3–4.6 s | one request on an idle 8× H100 server, 20-pair trial |
| Call time during the run ($W$) | 42–43 s | shard logs, 32 in flight, both servers |
| Throughput per server | 28–30 pairs/min | shard logs of the full run; both servers alike |
| 20-pair test | 20 requests (sent over about 31 s) finished within 38.2 s | 20-pair trial |
| Two servers together | 55–59 pairs/min | full run, first hour with both servers |
| Tokens per request | about 36,080 in (32,872 of them pictures), about 300 out | request log |
| Router CPU per pair ($c$) | about 51 core-seconds | 200-pair test on the 80-core router (10,199 core-seconds / 200) |
| Router allowance and budget | `cpu.max` 8000000 100000 → 80 cores; $B$ = 78 | router cgroup; the run log's `CPU_BUDGET` line |
| Router snapshots | 77 and 64 cores busy; later 0 | `cpu.stat` samples during the run |
| CPU pressure | `some` avg10 about 29%, avg60 about 20–40% | `cpu.pressure` during the run |
| Throttling, 80-core router | 0 throttled periods | `cpu.stat` |
| Throttling, 14-core test router | 98% of periods throttled (781,682 of 795,564) | `cpu.stat`, October run |
| Window 64 vs 32 (October run) | calls 81–116 s vs about 38 s; 24–26 waiting; speed unchanged | main captioning run, whole videos at 512p |

The figures are made by [`scripts/make_cpu_throttling_figs.py`](scripts/make_cpu_throttling_figs.py); the burst figure is a small simulation using the parameters in this table.
