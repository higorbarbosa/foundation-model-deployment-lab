# Hands-on | Foundation Model Deployment Strategies on AWS with Amazon Bedrock and SageMaker AI

[Português (Brasil)](README.pt-BR.md) · **FinRoute** · AIP-C01 · Skill 2.2.1

When a team adds AI to a product, choosing a model is only part of the job. Someone also has to decide how much infrastructure to keep running between requests. A quiet Sunday and a busy Monday can lead to very different answers.

## The use case

At our fictional bank, FinRoute explains banking terms to customers, summarizes pending applications for reviewers and assigns categories to purchases. A reviewer needs a sentence about a missing document. The statement screen needs just one word for a taxi ride. Should we send both to a language model?

We’ll route real requests to **Nova Micro on demand** and a **scikit-learn CPU endpoint**, then use a separate simulator to plan dedicated capacity for the review queue. No credit decisions are made. No Provisioned Throughput is purchased.

[Recorded responses](sample/run.json) · [Downloadable dashboard](report.html) · [Code guide](code/README.md)

**Two ways to follow along.** For a free 10-minute replay, open report.html on GitHub, choose **Download raw file** and open the downloaded file in your browser. For the live route, allow 20–35 minutes. The last two tabs contain editable projections.

## Signed hybrid inference with API Gateway, Lambda and SageMaker AI

![One API, two inference targets and separate service metrics.](architecture/flow-en.png)

*One API, two inference targets and separate service metrics.* · [SVG](architecture/flow-en.svg)

1. **CloudShell** runs a Python client. It signs POST /route with temporary credentials. API Gateway checks the caller’s execute-api:Invoke permission.
2. **Lambda** validates the operation and input length. Its role can call only the specified model and endpoint for inference.
3. **Bedrock** receives a Converse request for an explanation or summary. We record tokens, response and elapsed time.
4. **SageMaker AI** hosts a small classifier trained at startup from 12 examples. The result returns through the same API. A private S3 bucket holds the code and examples.
5. **CloudWatch** collects metrics independently. A separate EventBridge Scheduler timer requests endpoint deletion after one hour. You still need to clean up.

<details><summary>Mermaid</summary>

```mermaid
flowchart LR
 subgraph AWS[us-east-1]
 CS[CloudShell] -->|SigV4| API[API Gateway]
 API --> L[Lambda]
 L -->|faq / priority| B[Bedrock On-Demand]
 L -->|transaction| S[SageMaker AI]
 S3[S3] -.->|model.tar.gz| S
 T[Scheduler] -.->|DeleteEndpoint| S
 L --> C[CloudWatch]
 S --> C
 end
```
</details>

## Prerequisites

- [ ] Sign in to a sandbox AWS account. Select **US East (N. Virginia)**. Use a role allowed to manage the resources shown above, the private bucket, log groups and three lab IAM roles, pass those roles and invoke the signed API. Avoid root.
- [ ] In **Service Quotas → AWS services → Amazon SageMaker**, check that at least one unit of **ml.m5.large for endpoint usage** is available. Check [Nova Micro access](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html) in us-east-1. An active listing alone does not prove access.
- [ ] Open standard [AWS CloudShell](https://docs.aws.amazon.com/cloudshell/latest/userguide/welcome.html) from the console header. Use the public environment with internet access, Git, Python 3, boto3 and AWS CLI. It inherits your console session. No local installation is required.

**Budget · us-east-1 · Dec 28, 2026.** The [SageMaker AI](https://aws.amazon.com/sagemaker/ai/pricing/) rate used here is $0.115/hour, even when idle. [Bedrock](https://aws.amazon.com/bedrock/pricing/) standard Nova Micro rates are $0.035 per million input tokens and $0.14 per million output tokens. Allow roughly $0.03–0.25 for one short run including small supporting charges, before credits and taxes. Prices can change. The timer is a safeguard, not a budget limit.

### 1. Prepare the classifier

#### Explore the project

📂 **foundation-model-deployment-lab/**<br>
├─ 📄 [`code/inference.py`](code/inference.py) — runs the classifier<br>
├─ 📄 [`lab.py`](lab.py) — manages deployment stages<br>
└─ 📄 [`report.html`](report.html) — opens the recorded run locally

☁️ **What gets created** · `lab.py prepare` — Prepare creates an S3 bucket for artifacts. The start step launches a billable SageMaker endpoint. The api step adds API Gateway and Lambda for routing.

Run these checks in CloudShell. Confirm the account privately. Use one fresh directory per run. Keep the hidden .session file until cleanup.

```bash
aws sts get-caller-identity
aws --version
git --version
python3 -c 'import boto3; print(boto3.__version__)'
git clone https://github.com/higorbarbosa/foundation-model-deployment-lab.git
cd foundation-model-deployment-lab
ls -1
```

Check that the listing includes `code`. If it’s missing, check your directory with `pwd` before continuing.

```bash
python3 lab.py prepare
```

[lab.py](lab.py) creates a unique bucket and uploads model.tar.gz. Inspect [the labels](code/examples.json) and [the classifier](code/inference.py). TF-IDF gives words weights. Multinomial Naive Bayes picks one of three categories. Even an unfamiliar input gets a label. A real bank would need a review path for uncertain cases.

When prepare finishes, note the bucket name in CloudShell. The AWS screenshots follow a fresh deployment. The dashboard retains the original benchmark, so IDs and timings will differ.

![CloudShell preparation log.](images/infra-create-cloudshell.png)

*CloudShell preparation log.*

In S3, open weights/ in your finroute bucket. Check that model.tar.gz is present and nonempty. The container needs this archive to load the classifier code.

![Classifier archive in S3.](images/infra-console-s3.png)

*Classifier archive in S3.*

### 2. Start the endpoint and signed API

```bash
python3 lab.py start
python3 lab.py api
python3 lab.py status
```

Start schedules deletion before requesting the instance. While SageMaker loads the container, api installs the router. Repeat only **python3 lab.py status** until **InService**. If you see **Failed**, read the reason, check CloudWatch Logs and proceed to cleanup. Use **Deployment** in the recorded report as a reference, then export your own in step 5.

In SageMaker AI → Inference → Models, open the finroute model. Match Model data location to the archive. The image provides scikit-learn and SAGEMAKER_PROGRAM identifies the entry script.

![Scikit-learn image and entry script.](images/infra-console-model.png)

*Scikit-learn image and entry script.*

Open the matching entry under Endpoint configurations. Check that AllTraffic specifies one ml.m5.large instance. This is where the deployment selects the hardware.

![Production variant and instance count.](images/infra-console-variant.png)

*Production variant and instance count.*

Find the name printed by status under Endpoints. Creating means SageMaker is still provisioning the environment. Keep checking status instead of running start again.

![Endpoint provisioning in progress.](images/infra-console-creating.png)

*Endpoint provisioning in progress.*

Refresh until you see InService. The endpoint can now accept traffic. A request through the API will test the rest of the path.

![Endpoint ready for traffic.](images/infra-verify-endpoint.png)

*Endpoint ready for traffic.*

In API Gateway, open Routes → POST /route. Look for IAM (built-in) under Authorization. Opening the URL in a browser sends an unsigned GET and will not test this route.

![IAM on the POST route.](images/infra-console-route.png)

*IAM on the POST route.*

Now compare the configuration with the deployment recorded in the dashboard.

![Gateway. AWS_IAM requires a signature and permission on the route.](images/01.png)

*Gateway. AWS_IAM requires a signature and permission on the route.*

In Lambda → Configuration → General configuration, check the 28-second timeout. The function can time out even when the endpoint is healthy.

![Lambda memory and timeout.](images/infra-console-lambda.png)

*Lambda memory and timeout.*

The Lambda timeout is 28 seconds. Increasing it alone cannot extend a caller’s deadline. A 502 here signals an upstream error caught by the router or a gateway integration problem.

![Router. Match the 512 MB allocation to the function configuration.](images/02.png)

*Router. Match the 512 MB allocation to the function configuration.*

The cap of 64 limits generated tokens. It does not charge you for unused tokens. Check the stop reason if a sentence ends abruptly.

![On-Demand. FAQ and priority share one model ID.](images/03.png)

*On-Demand. FAQ and priority share one model ID.*

In **SageMaker AI → Inference → Endpoints**, find the name printed by status. A count of one keeps the lab small but provides no second replica for failover.

![CPU endpoint. The image tag identifies the scikit-learn runtime.](images/04.png)

*CPU endpoint. The image tag identifies the scikit-learn runtime.*

In EventBridge Scheduler → Schedules, check for Enabled and compare the UTC deletion time with your test window. The schedule protects the endpoint. Run cleanup for the other resources.

![Scheduled endpoint deletion.](images/infra-console-schedule.png)

*Scheduled endpoint deletion.*

Check the UTC deadline. The timer only targets the endpoint. If it has already fired, skip further calls and clean up.

![Cleanup timer. Your timestamp will differ from this recording.](images/05.png)

*Cleanup timer. Your timestamp will differ from this recording.*

### 3. Inspect the routing decision

![The operation is explicit. There is no hidden intent classifier or automatic overflow.](architecture/routes-en.png)

*The operation is explicit. There is no hidden intent classifier or automatic overflow.* · [SVG](architecture/routes-en.svg)

1. **faq** asks Nova Micro to explain a term.
2. **priority** asks the same model to summarize facts. Only the instruction changes. In production, derive entitlement from trusted identity data.
3. **transaction** invokes the CPU endpoint. No text is sent to Bedrock on this branch.

Use [the signed client](code/api.py) with fictional text only. These optional calls contribute to CloudWatch totals. [The handler](code/handler.py) accepts 1–400 characters after trimming.

```bash
python3 lab.py ask faq "What is a pending charge?"
python3 lab.py ask priority "The application is waiting for proof of address."
python3 lab.py ask transaction "city taxi fare"
python3 lab.py ask unknown "test"
```

Open **Playground → Case 1**. A payroll slip is present, but proof of address is missing. Does the sentence preserve that distinction?

![Case 1. The model identified the missing document.](images/06.png)

*Case 1. The model identified the missing document.*

In Case 2, receiving the paperwork doesn’t mean the signatures have been verified. Read the verb carefully.

![Case 2. The review is still in progress.](images/07.png)

*Case 2. The review is still in progress.*

Now look at the employer check. A status update that sounds like an approval would be a serious error, even with HTTP 200.

![Case 3. Employment verification is pending.](images/08.png)

*Case 3. Employment verification is pending.*

Switch to FAQ. The destination stays the same, but the system instruction now asks for an explanation.

![FAQ 1. The pending charge is described without assuming it has settled.](images/09.png)

*FAQ 1. The pending charge is described without assuming it has settled.*

The statement-cycle example took over a second. One slow response is a reason to investigate, not evidence that dedicated throughput would solve it.

![FAQ 2. Client and SDK timers cover different intervals.](images/10.png)

*FAQ 2. Client and SDK timers cover different intervals.*

Check the third answer against a virtual debit card. Calling every card plastic is too narrow. Keep this example in a quality test suite.

![FAQ 3. Technical success can coexist with an incomplete answer.](images/11.png)

*FAQ 3. Technical success can coexist with an incomplete answer.*

Next, select Taxi. The receipt needs a category, so Lambda bypasses the language model.

![Taxi. The CPU endpoint returned transport.](images/12.png)

*Taxi. The CPU endpoint returned transport.*

Compare the market description with the training vocabulary. Familiar words make this an easy example.

![Market. The classifier returned groceries.](images/13.png)

*Market. The classifier returned groceries.*

Try an electricity bill. These three checks demonstrate routing. Several words also appear in training, so the checks cannot establish accuracy on new merchants.

![Power. The category is utilities. The route has no token count.](images/14.png)

*Power. The category is utilities. The route has no token count.*

Finally, send an unsupported operation. The signed call reaches the function but stops before either model.

![Invalid. HTTP 400 is the expected result.](images/15.png)

*Invalid. HTTP 400 is the expected result.*

### 4. Run a bounded traffic test

```bash
python3 lab.py run
```

Expect one rejection, three warm-ups and 39 measured requests. Each scenario uses a fixed worker pool. A free worker picks up the next ticket immediately. This is a short closed-loop test, not a sustained arrival rate or a load limit.

![Steady. One client sends nine priority summaries in sequence.](images/16.png)

*Steady. One client sends nine priority summaries in sequence.*

Burst changes both the operation and concurrency. Compare the shape of the wait times without attributing every difference to concurrency.

![Burst. Three workers share nine FAQ calls.](images/17.png)

*Burst. Three workers share nine FAQ calls.*

The terminal names the next scenario Local. That means a specialized model in our AWS deployment. It still runs remotely on SageMaker.

![CPU. Nine classifications, with no generative tokens.](images/18.png)

*CPU. Nine classifications, with no generative tokens.*

Mixed makes the router alternate between tasks. Count the four CPU calls and eight generations. All 12 share the same public API protected by IAM.

![Mixed. The request type determines the destination on every row.](images/19.png)

*Mixed. The request type determines the destination on every row.*

Read the status codes by group in CloudShell. All 39 requests across Steady, Burst, Local and Mixed returned 200 in this run. The deliberately invalid request is separate.

![Status codes by traffic group.](images/infra-verify-request.png)

*Status codes by traffic group.*

### 5. Save the measurements and open your dashboard

Allow a few minutes for CloudWatch. If a series is empty, run metrics again before cleanup. Then build the dashboard using your own run.json. Omitting the argument loads the GitHub sample instead.

```bash
python3 lab.py metrics
python3 replay.py run.json
pwd
```

In **Actions → Download file**, enter the path printed by pwd followed by /report.html. Repeat for /run.json if you want the raw data. Open the HTML locally. **You can jump to step 9 now** to stop billing and read the rest offline.

### 6. Read the results

| Scenario | Workers | HTTP 200 | Mean ms | p95 ms | Requests/s |
|---|---:|---:|---:|---:|---:|
| Steady | 1 | 9 | 329.67 | 382 | 3.03 |
| Burst | 3 | 9 | 494.89 | 1033 | 5.44 |
| CPU | 3 | 9 | 81.22 | 128 | 33.71 |
| Mixed | 3 | 12 | 249.67 | 392 | 11.08 |

The client timer spans the HTTP round trip after signing. The SDK timer measures the model call inside Lambda, including the response read. Neither measures time to first token.

![Mean. The 12 mixed requests averaged about 250 ms.](images/20.png)

*Mean. The 12 mixed requests averaged about 250 ms.*

The mixed average hides different tasks. With 9 or 12 observations, nearest-rank p95 is simply the maximum. Repeat with a representative workload before committing to an SLA.

![p95. The slowest FAQ request took 1,033 ms.](images/21.png)

*p95. The slowest FAQ request took 1,033 ms.*

Divide successful requests by elapsed wall time. Adding client durations counts overlapping time more than once.

![Throughput. The mixed run completed 12 calls in 1.083 seconds.](images/22.png)

*Throughput. The mixed run completed 12 calls in 1.083 seconds.*

Check the denominator. Neither the invalid request nor the warm-ups belong in the benchmark.

![Success. All 39 measured calls returned HTTP 200.](images/23.png)

*Success. All 39 measured calls returned HTTP 200.*

**Recorded token cost.** Including the two generative warm-ups, Nova Micro processed 800 input and 496 output tokens. At the rates above, that is about US$0.00009744 for generation alone. The short-lived CPU endpoint was the larger expense. Run `python3 code/check.py` to check the published sample offline.

### 7. Reconcile CloudWatch with the client

Open **CloudWatch → Metrics → All metrics → Lambda → By Function Name**. Select the lab function, one-minute periods and Sum for Invocations. Our run used only the benchmark command. If you tried the four manual calls, expect extra invocations.

![Lambda calls. 39 measured + 3 warm-ups + 1 invalid = 43.](images/24.png)

*Lambda calls. 39 measured + 3 warm-ups + 1 invalid = 43.*

Change to Duration and Average. A Lambda invocation can include validation and network waits. The client also waits for the gateway.

![Duration. The recorded one-minute mean was 205.83 ms.](images/25.png)

*Duration. The recorded one-minute mean was 205.83 ms.*

Filter by EndpointName and VariantName **AllTraffic**. The initial export showed 13 invocations. A second query for the same minute returned 14, matching nine CPU calls, four mixed classifications and one warm-up. Both readings are in the JSON.

![Endpoint calls. CloudWatch returned 14 invocations after consolidation.](images/26.png)

*Endpoint calls. CloudWatch returned 14 invocations after consolidation.*

ModelLatency uses microseconds. Convert the value before comparing it with the client. The samples and aggregation windows also need to match.

![Model latency. 5,180.07 µs is about 5.18 ms.](images/27.png)

*Model latency. 5,180.07 µs is about 5.18 ms.*

### 8. Compare operating costs and plan model units

Open **Cost explorer** in FinRoute. These are editable estimates, separate from the AWS billing console. Multiply daily generations by days and mean input and output tokens, then apply the respective prices. Add CPU hours separately. The two routes do different jobs, so equal spend does not imply interchangeability.

![Pilot. At two hours per day, CPU hosting accounts for US$6.90 over 30 days.](images/28.png)

*Pilot. At two hours per day, CPU hosting accounts for US$6.90 over 30 days.*

Growing assumes eight hours of daily hosting. Achieving that requires a lifecycle strategy. The deployed endpoint keeps running until deleted.

![Growing. Change hours and token demand separately.](images/29.png)

*Growing. Change hours and token demand separately.*

Busy assumes 100,000 generations per day. These short prompts give a low token bill. Try larger token prices to see the sensitivity, and measure your own token mix before forecasting.

![Busy. Twelve hours of daily CPU hosting cost US$41.40 in the example.](images/30.png)

*Busy. Twelve hours of daily CPU hosting cost US$41.40 in the example.*

Keep the demand fixed and switch to Always on. The difference is entirely due to 360 additional hours of hosting. Neither scenario proves that one CPU can handle that traffic.

![Always on. A 30-day month has 720 hours of hosting.](images/31.png)

*Always on. A 30-day month has 720 hours of hosting.*

![Illustrative throughput limits. These are not Nova Micro specifications or an AWS quote.](architecture/capacity-en.png)

*Illustrative throughput limits. These are not Nova Micro specifications or an AWS quote.* · [SVG](architecture/capacity-en.svg)

Before considering [Provisioned Throughput](https://docs.aws.amazon.com/bedrock/latest/userguide/prov-throughput.html), verify model, version, Region, quotas, commitment and available terms. In the Bedrock console, review Provisioned Throughput without placing an order. Our calculator assumes a hypothetical supported model. Real provisioned calls must target the provisioned model ARN with the appropriate IAM policy.

1. Divide peak input tokens per minute by the input allowance per model unit (MU) and round up.
2. Repeat for output. Longer answers may change the binding constraint.
3. Take the larger result as an initial estimate. Validate it against the actual service terms and measured latency.

![Input bound. 60,000 input tokens per minute require three example units.](images/32.png)

*Input bound. 60,000 input tokens per minute require three example units.*

Switch to Output bound. With 30,000 input and 12,000 output tokens per minute, the ceilings are two and three units. The same units serve both dimensions.

![Output bound. Use three units, not five.](images/33.png)

*Output bound. Use three units, not five.*

Balanced lands exactly on both limits. A small increase in either direction can push the estimate up by one unit.

![Balanced. Two units leave no headroom in this simplified calculation.](images/34.png)

*Balanced. Two units leave no headroom in this simplified calculation.*

Peak needs six units. At a fictional US$2 per MU-hour, full coverage costs US$12 per hour, or US$8,640 for 720 hours. For the **same eligible model and token mix**, divide that hourly price by the on-demand cost per generation to estimate break-even generations per hour. For example, at US$0.002 per generation, the threshold is 6,000 per hour. Check that this volume actually fits the reservation.

![Peak. Price the whole reservation, including idle hours.](images/35.png)

*Peak. Price the whole reservation, including idle hours.*

Keep the same peak and reduce the allocation to three. Overflow exposes the shortfall. A production router might queue excess work or invoke a separately authorized on-demand target when policy permits. Avoid duplicate processing. No automatic failover is implemented here.

![Overflow. Three additional units would be needed under these assumptions.](images/36.png)

*Overflow. Three additional units would be needed under these assumptions.*

### 9. Clean up and verify

From the same CloudShell directory, run this even if deployment failed. Download the report first. Keep the terminal open while deletion finishes.

```bash
python3 lab.py clean
```

Wait for **Endpoint absent** and the final removal message. Search for your finroute- prefix in SageMaker Endpoints, Endpoint configurations and Models. Check Lambda, API Gateway, S3, IAM roles, EventBridge Scheduler and CloudWatch log groups. The script removes the contents of the lab bucket, so keep unrelated files out of it. Metrics expire separately. Delete your temporary CloudShell clone only after verification.

Read both final lines in CloudShell. Endpoint absent confirms the hosted endpoint is gone. The next line reports cleanup of the supporting resources.

![Cleanup confirmation in CloudShell.](images/infra-cleanup-cloudshell.png)

*Cleanup confirmation in CloudShell.*

## Troubleshooting

- **403** — Check Region, temporary credentials and execute-api:Invoke. Keep IAM enabled.
- **502** — Inspect the returned error and the Lambda and endpoint logs. Check Nova Micro availability, permissions and InService. Clean up before restarting a failed deployment.
- **Missing metrics** — Wait for CloudWatch ingestion and repeat metrics. Counts are cumulative over the last hour for this lab ID. If interrupted during cleanup, keep .session and retry clean.

## Exam tips

> **1. Unpredictable demand.** Start with on-demand inference and check service quotas. Low volume alone does not guarantee latency.

> **2. Steady demand.** Compare measured token rates and commitment cost for the same model before reserving capacity.

> **3. Narrow classification task.** Consider a specialized endpoint when the output is a small set of labels. Validate accuracy and idle cost.

## Summary

FinRoute needed an explanation, a factual summary and a category. We served the first two on demand and used a CPU classifier for the third. The next decision is whether the review workload is steady enough to justify a commitment. A three-second test is a good routing check. Bring a longer traffic history to the purchasing decision.
