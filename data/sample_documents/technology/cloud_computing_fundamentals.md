# Cloud Computing Fundamentals

Cloud computing delivers computing resources such as servers, storage, databases and networking over
the internet on demand, with pay-as-you-go pricing. This document explains the service models, the
availability building blocks and the cost levers that every team using the cloud should understand.

## Service Models

| Model | Provider manages | Customer manages | Example workloads |
|---|---|---|---|
| IaaS (Infrastructure as a Service) | Physical hardware, network, virtualisation | Operating system, runtime, application, data | Virtual machines, block storage |
| PaaS (Platform as a Service) | Everything up to the runtime | Application code and data | Managed databases, app platforms |
| SaaS (Software as a Service) | The complete application | Configuration and user data | Email, CRM, collaboration tools |

The further a service is toward SaaS, the less operational work the customer does and the less control
the customer has.

## Shared Responsibility

Security in the cloud is a shared responsibility. The provider is responsible for the security of the
cloud: data centres, hardware and the virtualisation layer. The customer is responsible for security in
the cloud: identity and access management, network rules, encryption settings and the data itself.
Misconfigured access permissions, not provider failures, cause most cloud data exposures.

## Regions and Availability Zones

A region is a geographic area that contains several availability zones. An availability zone is one or
more data centres with independent power, cooling and networking. Production workloads must be deployed
across at least two availability zones so that the failure of one zone does not cause an outage.
Deploying across regions protects against regional failures but adds cost and data replication latency.

## Scaling

Vertical scaling means moving to a larger machine; horizontal scaling means adding more machines behind a
load balancer. Horizontal scaling requires stateless application servers, with session state kept in a
shared store. Autoscaling groups add or remove instances automatically; the default policy keeps average
CPU utilisation near a 70% target.

Serverless functions run code without managing servers and are billed per invocation and execution time.
They scale to zero when idle, but the first request after a period of inactivity can suffer a cold start
delay while a new execution environment is created.

## Pricing Models

| Pricing model | Commitment | Typical discount versus on-demand | Main risk |
|---|---|---|---|
| On-demand | None | 0% | Highest unit price |
| Reserved or committed use | 1 or 3 years | 30% to 60% | Paying for unused capacity |
| Spot or preemptible | None | Up to 90% | Instances can be reclaimed with about two minutes of notice |

Spot capacity suits fault-tolerant batch jobs such as model training or data backfills; it is not
suitable for databases or user-facing services.

## Availability and SLAs

A service level agreement (SLA) expresses availability as a percentage of time. Each additional "nine"
reduces the permitted downtime by a factor of ten.

| Availability | Downtime per year | Downtime per month (30 days) |
|---|---|---|
| 99% | 3.65 days | 7.2 hours |
| 99.9% | 8.76 hours | 43.2 minutes |
| 99.95% | 4.38 hours | 21.6 minutes |
| 99.99% | 52.6 minutes | 4.3 minutes |

The availability of a system that depends on several services in series is the product of their
availabilities, so two components with 99.9% availability each give about 99.8% overall.

## Cost Management

All resources must carry `owner`, `environment` and `cost-centre` tags so that costs can be allocated to
teams. Budgets send alerts when spending reaches 80% and 100% of the monthly budget. Idle development
environments are shut down outside working hours, and storage older than 90 days moves to a cheaper
archive tier.

Synthetic document created for a demonstration knowledge base.
