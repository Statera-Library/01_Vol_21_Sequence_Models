**Volume 21. Sequence Model**

# 04. Seq2Seq

## 04.00 Seq2Seq Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

시퀀스 투 시퀀스(Sequence-to-Sequence, Seq2Seq) 모델링은 입력 시퀀스(Input Sequence)를 출력 시퀀스(Output Sequence)로 변환하도록 설계된 기본적인 딥러닝(Deep Learning) 접근 방식으로, 두 시퀀스의 길이, 구조 및 표현 방식은 서로 다를 수 있다. 고정된 차원의 출력을 생성하는 기존의 분류(Classification) 또는 회귀(Regression) 모델과 달리, Seq2Seq 모델은 관련 문맥 정보(Contextual Information)와 순차적 의존성(Sequential Dependency)을 유지하면서 구조화된 시퀀스를 생성한다.

Seq2Seq 모델의 개발은 순차 학습(Sequential Learning)의 발전 과정에서 중요한 이정표를 나타낸다. 전통적인 순환 신경망(Recurrent Neural Network, RNN)은 순환 은닉 상태(Recurrent Hidden State)를 통해 순차 정보를 처리하며, 장단기 기억(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU) 아키텍처는 시간적 정보(Temporal Information)의 유지 능력을 향상시킨다. Seq2Seq는 하나의 시퀀스를 다른 시퀀스로 변환하기 위한 체계적인 프레임워크(Framework)를 확립함으로써 이러한 기능을 확장한다.

Seq2Seq 모델링의 주요 개발 동기 중 하나는 가변 길이 입력 및 출력(Variable-Length Input and Output)을 처리해야 한다는 요구사항이다. 예를 들어, 기계 번역(Machine Translation)에서 한 언어의 10개 단어로 구성된 문장은 다른 언어의 15개 단어로 구성된 문장에 대응할 수 있다. 성공적인 모델은 입력 단어 사이의 관계를 이해하고, 시퀀스 요소 간의 직접적인 일대일 대응(One-to-One Correspondence)을 요구하지 않으면서 적절한 출력을 생성해야 한다.

전통적인 Seq2Seq 아키텍처는 인코더(Encoder)와 디코더(Decoder)라고 불리는 두 가지 주요 신경망 구성요소(Neural Network Component)로 구성된다. 인코더는 입력 시퀀스를 처리하고 해당 정보를 내부 표현(Internal Representation)으로 변환하며, 디코더는 이러한 표현을 활용하여 목표 시퀀스(Target Sequence)를 생성한다. 이러한 역할 분리는 서로 다른 순차 데이터 영역 사이의 복잡한 변환을 학습하기 위한 유연한 아키텍처 기반(Architectural Foundation)을 확립한다.

인코더는 입력 시퀀스로부터 의미 있는 특징(Feature)과 문맥적 관계(Contextual Relationship)를 추출하는 역할을 담당한다. 순환 기반 Seq2Seq 아키텍처에서 인코더는 일반적으로 RNN, LSTM 또는 GRU를 사용하여 입력 요소를 순차적으로 처리한다. 각 시간 단계(Time Step)에서 은닉 상태(Hidden State)는 현재 입력과 이전 상태의 정보를 통합하며, 관측된 시퀀스에 대한 표현(Representation)을 점진적으로 구성한다.

초기의 순환 기반 Seq2Seq 아키텍처에서는 인코더의 최종 은닉 상태(Final Hidden State)가 고정 차원 문맥 벡터(Fixed-Dimensional Context Vector)의 역할을 수행한다. 이 벡터는 입력 시퀀스를 요약하고 디코더에 필요한 초기 문맥 정보를 제공한다. 이러한 표현의 효과는 인코딩 과정(Encoding Process) 전반에서 관련 의미적 정보(Semantic Information), 구조적 정보(Structural Information) 및 시간적 정보(Temporal Information)를 보존하는 인코더의 능력에 따라 결정된다.

디코더는 인코딩된 표현(Encoded Representation)과 이전에 생성된 요소를 조건으로 활용하여 출력 시퀀스를 생성한다. 텍스트 생성(Text Generation) 작업에서 디코딩(Decoding)은 일반적으로 특별한 시퀀스 시작 토큰(Beginning-of-Sequence Token)으로 시작된다. 이후 디코더는 시퀀스 종료 토큰(End-of-Sequence Token)이 생성되거나 사전에 정의된 최대 시퀀스 길이(Maximum Sequence Length)에 도달할 때까지 후속 토큰을 반복적으로 예측한다.

확률론적 관점(Probabilistic Perspective)에서 Seq2Seq 모델링은 입력 시퀀스가 주어졌을 때 출력 시퀀스의 조건부 확률 분포(Conditional Probability Distribution)를 학습하는 것을 목표로 한다. 전체 출력 시퀀스의 확률은 일반적으로 개별 출력 요소에 대한 조건부 확률의 곱으로 분해된다. 각각의 예측은 입력 표현(Input Representation)과 이전 출력 요소에 의존하며, 이를 통해 자기회귀 생성 과정(Autoregressive Generation Process)이 형성된다.

Seq2Seq 모델의 학습(Training)은 일반적으로 원하는 변환 관계를 보여주는 입력 및 목표 시퀀스 쌍(Paired Input and Target Sequences)을 필요로 한다. 기계 번역에서는 이러한 데이터 쌍이 서로 다른 언어로 작성된 대응 문장으로 구성된다. 지도 학습(Supervised Learning) 과정에서 인코더와 디코더의 매개변수(Parameter)는 예측된 출력 분포(Predicted Output Distribution)와 이에 대응하는 실제 정답 시퀀스(Ground-Truth Target Sequence) 사이의 차이를 최소화하도록 공동으로 최적화된다.

이산 시퀀스 생성(Discrete Sequence Generation) 작업에서는 범주형 교차 엔트로피(Categorical Cross-Entropy)가 일반적으로 학습 목적 함수(Training Objective)로 사용된다. 손실(Loss)은 유효한 목표 위치에 대해 계산되며, 패딩 토큰(Padding Token)은 적절한 마스킹 메커니즘(Masking Mechanism)을 통해 제외된다. 시간 역전파(Backpropagation Through Time, BPTT)는 순환 연산 전체에 걸쳐 기울기(Gradient)를 전파함으로써 인코더와 디코더가 정확한 시퀀스 변환을 지원하는 표현을 학습하도록 한다.

교사 강요(Teacher Forcing)는 디코더가 자신의 이전 예측값 대신 올바른 이전 목표 요소를 입력으로 받도록 하는 널리 사용되는 학습 전략(Training Strategy)이다. 이러한 접근 방식은 학습 과정에서 안정적인 조건 정보를 제공하고 초기 예측 오류(Prediction Error)가 후속 디코딩 단계에 즉각적으로 영향을 미치는 것을 방지한다. 이는 일반적으로 수렴(Convergence)을 개선하고 의미 있는 순차적 관계(Sequential Relationship)의 학습을 촉진한다.

그러나 교사 강요(Teacher Forcing)는 노출 편향(Exposure Bias)이라고 불리는 학습 조건(Training Condition)과 추론 조건(Inference Condition) 사이의 불일치를 발생시킨다. 학습 과정에서 디코더는 올바른 이전 목표 요소를 관측하지만, 추론 과정에서는 자신의 예측값에 의존해야 한다. 따라서 잘못된 예측이 후속 출력에 영향을 미칠 수 있으며, 특히 긴 시퀀스를 생성할 때 오류 누적(Error Accumulation)과 생성 품질(Generation Quality)의 저하로 이어질 수 있다.

추론 전략(Inference Strategy)은 예측된 확률 분포가 실제 출력 시퀀스로 변환되는 방식을 결정한다. 탐욕적 디코딩(Greedy Decoding)은 각 디코딩 단계에서 가장 높은 예측 확률을 가진 요소를 선택한다. 이러한 전략은 계산 효율성(Computational Efficiency)이 높고 구현이 간단하지만, 대안적인 시퀀스 조합을 명시적으로 평가하지 않기 때문에 전체 조건부 확률(Overall Conditional Probability)이 더 높은 출력 시퀀스를 놓칠 수 있다.

빔 탐색(Beam Search)은 디코딩 과정에서 여러 후보 시퀀스(Candidate Sequence)를 유지함으로써 이러한 한계를 해결한다. 각 시간 단계에서 후보 시퀀스는 확장되며 누적 점수(Accumulated Score)에 따라 평가된다. 이후 가장 유망한 후보들만 유지된다. 빔 탐색은 가능한 출력에 대한 보다 광범위한 탐색을 제공하지만, 빔 너비(Beam Width)가 증가하면 계산 비용(Computational Cost)도 증가하며 작업별 생성 품질(Task-Specific Quality)의 향상을 반드시 보장하지는 않는다.

샘플링 방법(Sampling Method)은 항상 가장 높은 확률의 후보를 선택하는 대신 확률적으로 출력 요소를 선택하는 대안적인 접근 방식을 제공한다. 온도 조정(Temperature Scaling), 상위 K개 샘플링(Top-k Sampling), 핵 샘플링(Nucleus Sampling) 등의 기법은 생성된 시퀀스의 다양성(Diversity)과 예측 가능성(Predictability)에 영향을 미칠 수 있다. 이러한 기법은 여러 가지 서로 다른 출력이 유효한 결과로 간주될 수 있는 대화 시스템(Dialogue System)과 창의적 생성(Creative Generation) 작업에서 특히 중요하다.

초기 Seq2Seq 아키텍처의 가장 중요한 한계 중 하나는 고정 차원 문맥 벡터 병목 현상(Fixed-Dimensional Context Vector Bottleneck)이다. 전체 입력 시퀀스를 단일 표현으로 압축하면 시퀀스 길이가 증가함에 따라 상당한 정보 손실(Information Loss)이 발생할 수 있다. 초기 인코딩 단계에서 처리된 중요한 세부 정보를 복원하기 어려워질 수 있으며, 이는 복잡한 장거리 의존성(Long-Range Dependency)을 포함하는 작업에서 모델의 성능을 저하시킨다.

어텐션 메커니즘(Attention Mechanism)은 이러한 표현 병목 현상(Representational Bottleneck)을 극복하기 위해 Seq2Seq 아키텍처에 도입되었다. 어텐션 기반 디코더(Attention-Based Decoder)는 단일 문맥 벡터에만 의존하는 대신 여러 인코더 은닉 상태에 접근할 수 있다. 각 디코딩 단계에서 모델은 관련성 점수(Relevance Score)를 계산하고 현재 예측에 특히 유용한 입력 위치를 강조하는 문맥 표현(Context Representation)을 구성한다.

가산 어텐션(Additive Attention)이라고도 불리는 바다나우 어텐션(Bahdanau Attention)은 디코더 상태와 인코더 표현 사이의 관계를 추정하기 위해 학습 가능한 점수 함수(Scoring Function)를 사용한다. 루옹 어텐션(Luong Attention)은 내적(Dot Product)과 일반적인 곱셈 기반 공식(General Multiplicative Formulation)을 포함하는 대안적인 점수 계산 방식을 도입한다. 두 메커니즘 모두 디코딩 과정에서 정보 검색(Information Retrieval)의 유연성을 향상시키고 동적 입출력 정렬(Dynamic Input-Output Alignment)의 학습을 지원한다.

어텐션 가중치(Attention Weight)는 입력 및 출력 시퀀스 요소 사이의 관계를 분석할 수 있는 기회도 제공한다. 기계 번역에서 어텐션 정렬 시각화(Attention Alignment Visualization)는 특정 목표 단어를 생성하는 과정에서 어떤 원본 단어가 더 높은 중요도를 부여받는지 보여줄 수 있다. 어텐션 가중치가 반드시 모델 동작(Model Behavior)에 대한 완전한 설명을 제공하는 것은 아니지만, 정성적 분석(Qualitative Analysis)과 아키텍처 디버깅(Architectural Debugging)을 지원할 수 있다.

기계 번역(Machine Translation)은 Seq2Seq 모델링의 가장 영향력 있는 응용 분야 중 하나이다. 인코더는 원본 언어 문장(Source-Language Sentence)의 표현을 학습하고, 디코더는 이에 대응하는 목표 언어 문장(Target-Language Sentence)을 생성한다. 이러한 아키텍처는 수작업으로 구성된 번역 규칙(Translation Rule)이나 사전에 정의된 단어 수준 정렬(Word-Level Alignment)을 요구하지 않으면서 문법적 변환(Grammatical Transformation), 의미적 관계(Semantic Relationship) 및 문맥적 의존성(Contextual Dependency)을 학습할 수 있도록 한다.

텍스트 요약(Text Summarization)은 상대적으로 긴 입력 시퀀스를 더 짧고 유익한 출력 시퀀스로 변환하는 또 다른 중요한 응용 분야이다. 생성형 요약(Abstractive Summarization) 모델은 기존 문장을 단순히 추출하는 대신 새로운 텍스트 표현을 생성한다. 성공적인 요약을 위해서는 생성된 시퀀스 전반에서 핵심 정보(Essential Information)의 보존, 의미적 일관성(Semantic Consistency), 사실적 정확성(Factual Accuracy) 및 논리적 정합성(Logical Coherence)이 요구된다.

대화 시스템(Dialogue System)은 Seq2Seq 아키텍처를 활용하여 사용자 메시지(User Message)와 대화 이력(Conversational History)을 적절한 응답으로 변환한다. 번역 작업과 달리 대화 생성(Dialogue Generation)에서는 하나의 입력에 대해 여러 개의 목표 시퀀스가 허용되는 경우가 많다. 따라서 이러한 시스템은 반복적이거나 일반적인 응답을 피하면서 문맥적 관련성(Contextual Relevance), 언어적 유창성(Linguistic Fluency), 응답 다양성(Response Diversity) 및 대화 일관성(Conversational Consistency) 사이의 균형을 유지해야 한다.

코드 생성(Code Generation)은 Seq2Seq 모델링을 자연어 설명(Natural Language Description), 소스 코드(Source Code) 및 구조화된 프로그래밍 표현(Structured Programming Representation) 사이의 변환으로 확장한다. 인코더는 기능적 요구사항(Functional Requirement)이나 기존 코드 시퀀스를 해석하고, 디코더는 이에 대응하는 프로그램 명령어(Program Instruction)를 생성할 수 있다. 그러나 구문적 정확성(Syntactic Correctness)만으로는 충분하지 않으므로, 생성된 코드를 평가하기 위해서는 기능 테스트(Functional Testing)와 실행 기반 평가(Execution-Based Evaluation)가 필수적이다.

Seq2Seq 패러다임(Seq2Seq Paradigm)은 자연어 처리(Natural Language Processing, NLP)에만 국한되지 않는다. 시계열 예측(Time-Series Forecasting)에서 인코더는 과거 관측값(Historical Observation)을 처리하고, 디코더는 여러 미래 시간 단계의 값을 예측할 수 있다. 유사한 아키텍처는 센서 측정값(Sensor Measurement)을 예측 궤적(Predicted Trajectory), 운영 상태(Operational State) 또는 행동 시퀀스(Action Sequence)로 변환할 수 있다. 연속 출력(Continuous Output) 응용 분야에서는 일반적으로 범주형 교차 엔트로피 대신 회귀 목적 함수(Regression Objective) 또는 확률적 예측 목적 함수(Probabilistic Forecasting Objective)가 요구된다.

효과적인 Seq2Seq 구현(Implementation)을 위해서는 시퀀스 전처리(Sequence Preprocessing), 토큰화(Tokenization), 임베딩 표현(Embedding Representation), 패딩(Padding) 및 마스킹(Masking)을 신중하게 관리해야 한다. 입력 및 목표 시퀀스에는 서로 다른 어휘 집합(Vocabulary)과 전처리 파이프라인(Preprocessing Pipeline)이 필요할 수 있다. 특별한 시퀀스 경계 토큰(Sequence Boundary Token), 일관된 인덱싱 규칙(Indexing Convention) 및 올바른 목표 시퀀스 이동(Target Shifting)은 학습과 추론 과정이 의도된 아키텍처에 따라 동작하도록 보장하는 데 필수적이다.

평가(Evaluation)는 개별 예측의 정확도(Prediction Accuracy)와 전체 생성 시퀀스의 품질을 모두 고려해야 한다. BLEU, ROUGE, 혼란도(Perplexity) 및 편집 거리(Edit Distance)와 같은 평가 지표(Evaluation Metric)는 모델 성능에 대한 서로 다른 관점을 제공한다. 이러한 지표의 적합성은 응용 분야에 따라 달라지며, 자동 평가(Automatic Evaluation)는 의미적 정확성(Semantic Correctness), 사실적 일관성(Factual Consistency), 기능적 유효성(Functional Validity) 및 운영 신뢰성(Operational Reliability)에 대한 작업별 평가(Task-Specific Assessment)를 통해 보완되어야 한다.

순환 기반 Seq2Seq 아키텍처는 순환 상태 전이(Recurrent State Transition)가 병렬 실행(Parallel Execution)을 제한하는 순차적 의존성을 발생시키기 때문에 계산상의 한계(Computational Limitation)에도 직면한다. 긴 입력 및 출력 시퀀스는 학습 시간(Training Time), 추론 지연 시간(Inference Latency) 및 메모리 사용량(Memory Consumption)을 증가시킬 수 있다. 이러한 한계는 모델이 실시간 응용 시스템(Real-Time Application), 자원 제약 환경(Resource-Constrained Environment) 또는 대규모 운영 시스템(Large-Scale Production System)에 배포될 때 더욱 중요해진다.

Seq2Seq 모델링의 발전은 궁극적으로 순환 상태 전이를 어텐션 기반 연산(Attention-Based Computation)으로 대체하는 트랜스포머 아키텍처(Transformer Architecture)의 개발에 기여하였다. 트랜스포머 인코더-디코더 모델(Transformer Encoder-Decoder Model)은 기본적인 시퀀스 변환 패러다임을 유지하면서 학습 과정에서 더 높은 수준의 병렬화(Parallelization)를 가능하게 하고, 멀리 떨어진 시퀀스 요소 사이의 직접적인 상호작용(Direct Interaction)을 지원한다. 그러나 자기회귀 디코딩(Autoregressive Decoding)은 일반적으로 추론 과정에서 여전히 순차적으로 수행된다.

딥러닝의 전반적인 발전 과정에서 Seq2Seq 모델링은 순환 신경망(Recurrent Neural Network), 어텐션 메커니즘(Attention Mechanism), 트랜스포머(Transformer) 및 현대 생성형 인공지능 시스템(Generative AI System)을 연결하는 중요한 개념적 가교(Conceptual Bridge)를 형성한다. 인코더-디코더 아키텍처(Encoder-Decoder Architecture), 조건부 생성(Conditional Generation), 교사 강요(Teacher Forcing), 추론 전략(Inference Strategy) 및 어텐션 메커니즘에 대한 이해는 더욱 발전된 시퀀스 변환 시스템(Sequence Transformation System)을 개발하는 데 필요한 이론적 기반(Theoretical Foundation)과 공학적 기반(Engineering Foundation)을 제공한다.

## 04.01 Encoder Decoder Architecture

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 시퀀스 투 시퀀스(Sequence-to-Sequence, Seq2Seq) 모델의 기반을 구성하는 핵심적인 구조적 프레임워크(Structural Framework)이다. 이 아키텍처는 상호 연결된 두 개의 신경망 구성요소(Neural Network Component)를 통해 입력 시퀀스(Input Sequence)의 처리와 출력 시퀀스(Output Sequence)의 생성을 분리한다. 이러한 구조적 분리는 개별 입력 및 출력 요소 사이의 직접적인 대응 관계를 요구하지 않으면서 서로 다른 길이, 표현 및 의미적 구조(Semantic Structure)를 가진 시퀀스의 변환을 가능하게 한다.

인코더(Encoder)의 주요 역할은 순차적 입력 데이터(Sequential Input Data)를 관련 문맥 정보(Contextual Information)를 포함하는 내부 표현(Internal Representation)으로 변환하는 것이다. 디코더(Decoder)는 이후 이러한 표현을 해석하고 적절한 목표 시퀀스(Target Sequence)를 생성한다. 두 구성요소는 서로 다른 계산 기능(Computational Function)을 수행하지만, 인코딩된 표현(Encoded Representation)이 디코딩 과정(Decoding Process)의 요구사항에 적합하도록 일반적으로 공동 학습(Joint Training)을 수행한다.

전통적인 순환 기반 인코더-디코더 아키텍처(Recurrent Encoder-Decoder Architecture)에서 인코더는 순환 신경망(Recurrent Neural Network, RNN), 장단기 기억(Long Short-Term Memory, LSTM) 또는 게이트 순환 유닛(Gated Recurrent Unit, GRU)을 사용하여 구현된다. 입력 시퀀스는 한 번에 하나의 요소씩 처리되며, 순환 은닉 상태(Recurrent Hidden State)는 각 시간 단계(Time Step)에서 갱신된다. 반복적인 상태 전이(State Transition)를 통해 인코더는 이전에 관측된 요소와 그 사이의 순차적 관계(Sequential Relationship)에 관한 정보를 점진적으로 통합한다.

인코더에 입력되기 전에 이산 입력 요소(Discrete Input Element)는 일반적으로 임베딩 계층(Embedding Layer)을 통해 수치적 표현(Numerical Representation)으로 변환된다. 자연어 처리(Natural Language Processing, NLP)에서 각각의 입력 토큰(Input Token)은 학습된 특성을 나타내는 밀집 벡터(Dense Vector)로 매핑된다. 센서 측정값(Sensor Measurement)이나 시계열 관측값(Time-Series Observation)과 같은 연속적인 순차 데이터(Continuous Sequential Data)의 경우, 순환 처리(Recurrent Processing)에 앞서 수치적 특징(Numerical Feature)을 정규화하고 적절한 차원 공간(Dimensional Space)으로 투영할 수 있다.

순환 인코딩(Recurrent Encoding)의 수학적 기반은 현재 입력 표현(Current Input Representation)과 이전 은닉 상태(Previous Hidden State)의 함수로 현재 은닉 상태(Current Hidden State)를 계산하는 것이다. 일반적으로 동일한 순환 매개변수(Recurrent Parameter)가 모든 시간 단계에서 공유된다. 이러한 매개변수 공유 메커니즘(Parameter-Sharing Mechanism)은 인코더가 일관된 계산 구조(Computational Structure)를 유지하면서 서로 다른 길이의 시퀀스를 처리하고 전이 가능한 순차적 의존성 패턴(Transferable Patterns of Sequential Dependency)을 학습할 수 있도록 한다.

전통적인 인코더-디코더 아키텍처에서 인코더의 최종 은닉 상태(Final Hidden State)는 입력 시퀀스를 나타내는 고정 차원 문맥 벡터(Fixed-Dimensional Context Vector)를 제공한다. 이러한 문맥 벡터는 인코더와 디코더 사이의 정보 인터페이스(Information Interface) 역할을 수행한다. LSTM을 사용하는 경우 최종 은닉 상태와 셀 상태(Cell State)를 모두 전달하여 디코더를 초기화할 수 있으며, 이를 통해 디코딩 과정에서 LSTM 기억 메커니즘(Memory Mechanism)이 유지한 정보에 접근할 수 있다.

문맥 벡터(Context Vector)를 원본 입력 시퀀스의 완전한 재구성(Complete Reconstruction)으로 해석해서는 안 된다. 대신 문맥 벡터는 목표 작업(Target Task)과 관련된 정보를 보존하도록 최적화된 학습 표현(Learned Representation)이다. 기계 번역(Machine Translation)에서는 언어적 의미(Linguistic Meaning)와 문법적 관계(Grammatical Relationship)를 유지해야 하는 반면, 궤적 예측(Trajectory Prediction)에서는 미래 관측값을 생성하는 데 필요한 시간적 동역학(Temporal Dynamics)과 움직임 특성(Movement Characteristic)을 보존해야 한다.

디코더는 인코딩된 정보(Encoded Information)와 내부 상태(Internal State)를 기반으로 출력 요소를 생성하는 조건부 시퀀스 생성기(Conditional Sequence Generator)로 동작한다. 자기회귀 디코더(Autoregressive Decoder)에서는 각각의 예측이 이전에 생성된 출력 요소에도 추가적으로 의존한다. 이러한 재귀적 생성 메커니즘(Recursive Generation Mechanism)은 모델이 연속적인 예측 사이의 의존성을 유지하고 작업의 요구사항에 맞게 출력 길이를 조정하면서 시퀀스를 점진적으로 구성할 수 있도록 한다.

디코딩 과정은 일반적으로 인코더 표현(Encoder Representation)으로부터 도출된 초기 상태(Initial State)에서 시작된다. 이산 시퀀스 생성(Discrete Sequence Generation)의 경우 특별한 시퀀스 시작 토큰(Beginning-of-Sequence Token)이 디코더의 초기 입력으로 제공된다. 디코더는 자신의 은닉 상태를 갱신하고 출력 확률 분포(Output Probability Distribution)를 계산한 후 다음 입력 요소를 선택하거나 전달받는다. 이러한 과정은 시퀀스 종료 토큰(End-of-Sequence Token)이 생성되거나 사전에 정의된 종료 조건(Stopping Condition)이 충족될 때까지 계속된다.

출력 투영 계층(Output Projection Layer)은 디코더 은닉 상태(Decoder Hidden State)를 목표 출력 공간(Target Output Space)과 호환되는 표현으로 변환한다. 텍스트 생성(Text Generation)에서는 이러한 투영을 통해 일반적으로 목표 어휘 집합(Target Vocabulary)에 대응하는 로짓 벡터(Logit Vector)가 생성된다. 소프트맥스 함수(Softmax Function)는 이러한 로짓을 범주형 확률 분포(Categorical Probability Distribution)로 변환한다. 연속 출력(Continuous Output) 응용 분야에서는 투영 계층이 수치적 예측값(Numerical Prediction)이나 연속 확률 분포(Continuous Probability Distribution)의 매개변수를 생성할 수 있다.

인코더와 디코더가 반드시 동일한 아키텍처 구성(Architectural Configuration)을 가져야 하는 것은 아니다. 입력 및 출력 영역(Input and Output Domain)의 특성에 따라 은닉 차원(Hidden Dimension), 순환 계층(Recurrent Layer)의 개수, 임베딩 차원(Embedding Dimension) 및 순환 셀 유형(Recurrent Cell Type)이 서로 다를 수 있다. 내부 차원이 서로 호환되지 않는 경우 학습 가능한 투영 계층(Learned Projection Layer)을 사용하여 인코더 표현을 적절한 디코더 초기화 상태(Decoder Initialization State)로 변환함으로써 추가적인 아키텍처 유연성(Architectural Flexibility)을 확보할 수 있다.

양방향 순환 인코더(Bidirectional Recurrent Encoder)는 기존의 단방향 인코더(Unidirectional Encoder)를 확장하는 중요한 접근 방식이다. 양방향 인코더는 입력 시퀀스를 순방향(Forward Direction)과 역방향(Backward Direction)으로 모두 처리하여 이전 및 이후의 문맥 정보를 표현에 통합할 수 있도록 한다. 결과적으로 생성된 은닉 상태는 연결(Concatenation)되거나 학습 가능한 변환(Learned Transformation)을 통해 결합될 수 있다. 그러나 이러한 접근 방식은 관련 미래 입력 요소에 대한 접근을 요구하므로 버퍼링(Buffering) 없이 엄격한 인과성을 유지해야 하는 스트리밍 응용 시스템(Causal Streaming Application)에는 적합하지 않다.

적층 순환 아키텍처(Stacked Recurrent Architecture)는 인코더와 디코더의 표현 능력(Representational Capacity)을 더욱 향상시킬 수 있다. 여러 순환 계층은 정보를 계층적으로 처리하며, 일반적으로 하위 계층(Lower Layer)은 상대적으로 국소적인 순차 패턴(Local Sequential Pattern)을 포착하고 상위 계층(Higher Layer)은 더욱 추상적인 문맥 표현(Abstract Contextual Representation)을 학습한다. 네트워크 깊이(Network Depth)의 증가는 모델링 능력을 향상시킬 수 있지만, 아키텍처 설계 과정에서 고려해야 하는 추가적인 계산 비용(Computational Cost), 메모리 요구사항(Memory Requirement) 및 최적화 문제(Optimization Challenge)를 발생시킨다.

지도 학습(Supervised Learning) 과정에서 인코더와 디코더는 입력 및 목표 시퀀스 쌍(Paired Input and Target Sequences)을 사용하여 공동으로 최적화된다. 인코더는 내부 표현을 생성하고 디코더는 연속적인 목표 위치(Target Position)에 대응하는 예측값을 생성한다. 시퀀스 수준 학습 목적 함수(Sequence-Level Training Objective)는 유효한 출력 요소 전반에 걸쳐 예측 오류(Prediction Error)를 집계한다. 기울기(Gradient)는 두 구성요소를 통해 전파되며, 이를 통해 인코더는 원하는 시퀀스 변환을 직접적으로 지원하는 표현을 학습할 수 있다.

교사 강요(Teacher Forcing)는 순환 디코더 학습(Recurrent Decoder Training)의 안정성과 효율성을 향상시키기 위해 일반적으로 사용된다. 디코더에 자신의 이전 예측값을 입력하는 대신 학습 과정에서 올바른 이전 목표 요소를 제공한다. 이는 신뢰할 수 있는 조건 정보(Conditioning Information)를 확립하고 출력 의존성(Output Dependency)의 학습을 촉진한다. 그러나 해당 아키텍처는 실제 정답 목표 요소(Ground-Truth Target Element)를 사용할 수 없고 예측 오류가 누적될 수 있는 자기회귀 추론(Autoregressive Inference)도 지원해야 한다.

가변 길이 시퀀스(Variable-Length Sequence)를 처리하려면 인코더, 디코더 및 데이터 전처리 파이프라인(Data Preprocessing Pipeline) 사이의 신중한 조정이 필요하다. 배치(Batch) 내의 입력 시퀀스는 일반적으로 공통 길이로 패딩(Padding)되며, 목표 시퀀스에는 독립적인 패딩이 필요할 수 있다. 적절한 마스킹(Masking)은 패딩된 요소가 순환 상태 갱신(Recurrent State Update), 어텐션 연산(Attention Computation) 또는 손실 계산(Loss Calculation)에 잘못 반영되는 것을 방지한다. 부적절한 패딩 관리는 인코딩된 표현을 왜곡하고 전체 모델의 정확도(Model Accuracy)를 저하시킬 수 있다.

초기 순환 기반 인코더-디코더 아키텍처의 주요 한계는 고정 차원 문맥 벡터에 대한 의존성이다. 입력 시퀀스가 길어지거나 복잡해질수록 모든 관련 정보를 단일 표현(Single Representation)으로 압축하는 것이 점점 어려워진다. LSTM과 GRU 아키텍처는 정보 유지 능력(Information Retention)을 향상시키지만, 이러한 표현 병목 현상(Representational Bottleneck)을 완전히 제거할 수는 없다. 특히 디코더가 멀리 떨어진 입력 위치(Distant Input Position)의 상세 정보를 필요로 하는 경우 이러한 한계가 더욱 두드러진다.

어텐션 메커니즘(Attention Mechanism)은 디코더가 최종 인코더 표현에만 의존하는 대신 전체 인코더 은닉 상태 시퀀스(Sequence of Encoder Hidden States)에 접근할 수 있도록 함으로써 이러한 한계를 해결한다. 각 디코딩 단계에서 디코더는 사용 가능한 인코더 상태에 대한 관련성 점수(Relevance Score)를 계산하고 동적으로 가중된 문맥 벡터(Dynamically Weighted Context Vector)를 구성한다. 이를 통해 아키텍처는 각각의 출력 예측 요구사항에 따라 입력 정보의 서로 다른 부분을 검색할 수 있다.

어텐션의 도입은 인코더-디코더 정보 인터페이스(Encoder-Decoder Information Interface)를 단일 압축 표현(Single Compressed Representation)에서 문맥에 따라 접근할 수 있는 표현들의 집합(Collection of Contextually Accessible Representations)으로 변화시킨다. 바다나우 어텐션(Bahdanau Attention)과 루옹 어텐션(Luong Attention)은 이러한 동적 상호작용(Dynamic Interaction)을 구현하는 대표적인 접근 방식이다. 이러한 메커니즘의 통합은 디코더가 입출력 정렬(Input-Output Alignment)을 학습하고 중요한 원본 정보를 보존하며 복잡한 구조적 관계(Structural Relationship)를 가진 긴 시퀀스를 처리하는 능력을 향상시킨다.

실제 응용 분야에서 인코더-디코더 아키텍처는 다양한 순차 데이터 영역(Sequential Domain) 사이의 변환을 지원한다. 기계 번역은 원본 언어 시퀀스(Source-Language Sequence)를 목표 언어 시퀀스(Target-Language Sequence)로 변환하며, 텍스트 요약(Text Summarization)은 긴 문서를 더 짧은 텍스트 표현(Textual Representation)으로 변환한다. 대화 시스템(Dialogue System)과 코드 생성(Code Generation)에서는 디코더가 인코더에서 추출한 의미적 정보(Semantic Information)를 조건으로 활용하여 응답이나 프로그래밍 명령어(Programming Instruction)를 생성한다.

인코더-디코더 아키텍처는 시계열 예측(Time-Series Forecasting), 로보틱스(Robotics) 및 산업용 센서 처리(Industrial Sensor Processing)에도 적용할 수 있다. 인코더는 과거 측정값(Historical Measurement)이나 관측된 시스템 상태(Observed System State)를 분석하고, 디코더는 미래 측정값(Future Measurement), 예측 궤적(Predicted Trajectory) 또는 행동 시퀀스(Action Sequence)를 생성할 수 있다. 이러한 응용 분야에서 아키텍처는 연속적인 수치 출력(Continuous Numerical Output), 시간적 일관성(Temporal Consistency), 물리적 제약조건(Physical Constraint) 및 여러 미래 시간 단계에 걸친 예측 오류의 누적을 고려해야 한다.

공학적 관점(Engineering Perspective)에서는 인코더와 디코더의 계산 특성(Computational Characteristic)을 독립적으로 평가해야 한다. 순환 인코더는 입력 위치 전반에 걸쳐 순차 처리 의존성(Sequential Processing Dependency)을 발생시키는 반면, 자기회귀 디코더는 연속적인 예측 단계를 통해 출력을 생성한다. 결과적인 추론 지연 시간(Inference Latency)은 입력 길이(Input Length), 출력 길이(Output Length), 은닉 차원 및 디코딩 전략(Decoding Strategy)에 따라 달라지므로, 실시간 시스템(Real-Time System)과 자원 제약 시스템(Resource-Constrained System)에서는 아키텍처 최적화(Architectural Optimization)가 특히 중요하다.

인코더-디코더 패러다임(Encoder-Decoder Paradigm)은 이후 순환 상태 전이를 어텐션 기반 연산(Attention-Based Computation)으로 대체하는 트랜스포머 아키텍처(Transformer Architecture)를 통해 확장되었다. 트랜스포머 인코더(Transformer Encoder)는 자기 어텐션(Self-Attention)을 통해 문맥 표현을 구성하며, 트랜스포머 디코더(Transformer Decoder)는 인과적 자기 어텐션(Causal Self-Attention)과 인코더 출력에 대한 교차 어텐션(Cross-Attention)을 결합한다. 이러한 아키텍처의 발전은 입력 표현과 조건부 출력 생성(Conditional Output Generation) 사이의 기본적인 역할 분리를 유지하면서 학습 병렬화(Training Parallelization)와 장거리 정보 접근(Long-Range Information Access)을 향상시킨다.

인코더-디코더 아키텍처에 대한 이해는 Seq2Seq 학습(Seq2Seq Training), 교사 강요(Teacher Forcing), 추론 전략(Inference Strategy) 및 어텐션 메커니즘을 학습하기 위한 필수적인 기반을 제공한다. 이 아키텍처의 핵심 원리는 입력 정보를 조건부 시퀀스 생성(Conditional Sequence Generation)을 지원하는 표현으로 유기적으로 변환하는 것이다. 이러한 원리는 순환 신경망, 트랜스포머, 멀티모달 학습 시스템(Multimodal Learning System) 및 구조화된 순차 변환(Structured Sequential Transformation)을 포함하는 고급 인공지능 응용 분야 전반에서 지속적으로 중요한 역할을 수행한다.

## 04.02 Training Seq2Seq [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

시퀀스 투 시퀀스(Sequence-to-Sequence, Seq2Seq) 모델의 학습(Training)은 입력 시퀀스(Input Sequence)와 출력 시퀀스(Output Sequence) 사이의 조건부 관계(Conditional Relationship)를 학습하도록 인코더-디코더 아키텍처(Encoder-Decoder Architecture)를 최적화하는 과정이다. 단일 레이블(Label)이나 수치값(Numerical Value)을 예측하는 기존의 지도 학습(Supervised Learning) 작업과 달리, Seq2Seq 학습은 가변 시퀀스 길이(Variable Sequence Length), 시간적 의존성(Temporal Dependency) 및 연속적인 출력 요소 사이의 관계를 고려해야 한다. 이러한 특성은 전문화된 데이터 준비(Data Preparation), 최적화(Optimization) 및 평가 절차(Evaluation Procedure)를 요구한다.

학습 과정은 일반적으로 입력 및 목표 시퀀스 쌍(Paired Input and Target Sequences)을 포함하는 데이터셋(Dataset)에서 시작된다. 각각의 데이터 쌍은 모델이 학습해야 하는 변환(Transformation)의 예시를 나타낸다. 기계 번역(Machine Translation)에서는 이러한 데이터 쌍이 서로 다른 언어의 대응 문장으로 구성되며, 시계열 예측(Time-Series Forecasting)에서는 과거 관측값(Historical Observation)과 미래 관측값(Future Observation)이 쌍을 이룬다. 이러한 데이터 쌍의 품질(Quality), 다양성(Diversity) 및 일관성(Consistency)은 모델의 일반화(Generalization)에 직접적인 영향을 미친다.

이산 시퀀스 생성(Discrete Sequence Generation)을 위해 입력 및 목표 시퀀스는 토큰화(Tokenization)와 어휘 집합 구성(Vocabulary Construction)을 통해 수치적 표현(Numerical Representation)으로 변환된다. 각각의 토큰(Token)에는 임베딩 계층(Embedding Layer)에서 처리할 수 있는 정수 식별자(Integer Identifier)가 할당된다. 시퀀스의 시작, 종료 및 패딩(Padding)을 나타내는 특수 토큰(Special Token)은 일관된 시퀀스 경계(Sequence Boundary)를 확립하고 학습 과정에서 효율적인 배치 처리(Batch Processing)를 지원하기 위해 도입된다.

학습 배치(Training Batch) 내의 가변 길이 시퀀스(Variable-Length Sequence)는 일반적으로 공통 길이로 패딩된다. 입력 및 목표 시퀀스는 서로 다른 최대 길이를 가질 수 있으므로 독립적인 패딩 연산(Padding Operation)이 필요하다. 마스킹 메커니즘(Masking Mechanism)은 유효한 시퀀스 위치(Valid Sequence Position)를 식별하고 패딩된 요소가 순환 상태 전이(Recurrent State Transition), 어텐션 계산(Attention Calculation) 또는 학습 손실(Training Loss)에 잘못 영향을 미치는 것을 방지한다. 길이 인식 배치 구성(Length-Aware Batching)은 불필요한 계산 오버헤드(Computational Overhead)를 추가적으로 줄일 수 있다.

인코더(Encoder)는 준비된 입력 시퀀스를 처리하고 목표 작업(Target Task)과 관련된 정보를 포함하는 내부 표현(Internal Representation)을 생성한다. 순환 아키텍처(Recurrent Architecture)에서 이러한 표현은 최종 은닉 상태(Final Hidden State), 최종 셀 상태(Final Cell State) 또는 전체 인코더 은닉 상태 시퀀스(Sequence of Encoder Hidden States)로 구성될 수 있다. 생성된 정보는 초기화 메커니즘(Initialization Mechanism), 어텐션 메커니즘(Attention Mechanism) 또는 두 접근 방식의 조합을 통해 디코더(Decoder)로 전달된다.

디코더는 인코딩된 정보(Encoded Information)를 전달받아 연속적인 목표 위치(Target Position)에 대한 예측값을 생성한다. 지도 학습 과정에서 디코더 입력 시퀀스(Decoder Input Sequence)는 일반적으로 목표 시퀀스를 한 위치만큼 이동시켜 구성한다. 시퀀스 시작 토큰(Beginning-of-Sequence Token)은 첫 번째 목표 요소 앞에 배치되며, 이를 통해 모델은 인코딩된 입력(Encoded Input)과 이전 목표 문맥(Preceding Target Context)을 기반으로 각각의 후속 요소를 예측하도록 학습한다.

확률론적 관점(Probabilistic Perspective)에서 Seq2Seq 학습은 입력 시퀀스가 주어졌을 때 목표 시퀀스의 조건부 가능도(Conditional Likelihood)를 최대화하는 것을 목표로 한다. 자기회귀 공식화(Autoregressive Formulation)에서는 전체 목표 시퀀스의 확률을 개별 출력 요소와 관련된 조건부 확률(Conditional Probability)로 분해한다. 이러한 공식화는 모델이 입출력 변환(Input-Output Transformation)과 연속적인 목표 요소 사이의 의존성을 모두 학습할 수 있도록 한다.

음의 로그 가능도 목적 함수(Negative Log-Likelihood Objective)는 조건부 확률 최대화(Conditional Probability Maximization)를 기울기 기반 최적화(Gradient-Based Optimization)에 적합한 최소화 문제(Minimization Problem)로 변환한다. 이산 출력 시퀀스(Discrete Output Sequence)의 경우 범주형 교차 엔트로피(Categorical Cross-Entropy)가 예측된 확률 분포(Predicted Probability Distribution)와 실제 정답 토큰(Ground-Truth Token) 사이의 차이를 측정하는 데 일반적으로 사용된다. 전체 학습 손실(Overall Training Loss)은 각 학습 배치 내의 유효한 목표 위치 전반에서 이러한 차이를 집계하여 계산된다.

손실 정규화(Loss Normalization)는 목표 시퀀스가 서로 다른 길이를 가질 때 특히 중요하다. 예측 오류(Prediction Error)를 단순히 합산하면 긴 시퀀스가 매개변수 갱신(Parameter Update)에 불균형적으로 기여할 수 있다. 일반적인 접근 방식은 누적 손실(Accumulated Loss)을 배치 내의 유효한 목표 토큰(Valid Target Token) 개수로 나누는 것이다. 일관된 최적화 동작(Optimization Behavior)을 유지하기 위해 패딩 위치(Padding Position)는 손실 계산(Loss Calculation)과 정규화 분모(Normalization Denominator) 모두에서 제외되어야 한다.

교사 강요(Teacher Forcing)는 Seq2Seq 학습 과정에서 디코더에 자신의 이전 예측값 대신 올바른 이전 목표 요소를 제공하기 위해 자주 사용된다. 이러한 접근 방식은 예측 오류의 즉각적인 전파를 감소시키고 보다 안정적인 조건 정보(Conditioning Information)를 제공한다. 교사 강요는 일반적으로 수렴(Convergence)을 향상시키지만, 학습 과정과 자기회귀 추론(Autoregressive Inference) 과정에서 경험하는 조건 사이에 차이를 발생시키기도 한다.

이러한 불일치는 일반적으로 노출 편향(Exposure Bias)이라고 불린다. 추론 과정에서 디코더는 오류를 포함할 수 있는 자신의 이전 예측값을 사용하여 후속 요소를 생성해야 한다. 따라서 올바른 목표 이력(Target History)만을 사용하여 학습된 모델은 잘못된 예측으로부터 복구하는 데 어려움을 겪을 수 있다. 스케줄 샘플링(Scheduled Sampling) 및 관련 학습 전략(Training Strategy)은 학습 과정에서 모델이 생성한 요소(Model-Generated Element)를 디코더 입력에 도입함으로써 이러한 불일치를 감소시키고자 한다.

시간 역전파(Backpropagation Through Time, BPTT)는 인코더와 디코더의 순환 연산(Recurrent Operation) 전반에 걸쳐 기울기(Gradient)를 계산하는 역할을 담당한다. 학습 손실은 디코더 상태(Decoder State), 인코더-디코더 정보 인터페이스(Encoder-Decoder Information Interface) 및 인코더 상태(Encoder State)를 통해 역방향으로 전파된다. 이러한 유기적인 기울기 흐름(Gradient Flow)은 인코딩(Encoding)과 디코딩(Decoding)을 독립적인 학습 문제로 처리하는 대신 두 구성요소가 공동으로 최적화된 표현(Jointly Optimized Representation)을 학습할 수 있도록 한다.

순환 기반 Seq2Seq 학습은 특히 긴 입력 또는 출력 시퀀스를 처리할 때 기울기 소실(Vanishing Gradient)과 기울기 폭발(Exploding Gradient) 문제에 취약하다. 장단기 기억(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU) 아키텍처는 게이트 기반 상태 전이(Gated State Transition)를 통해 정보를 보존하고 기울기 전파(Gradient Propagation)를 개선한다. 기울기 클리핑(Gradient Clipping) 또한 과도하게 큰 기울기 노름(Gradient Norm)을 제한하기 위해 일반적으로 적용되며, 학습 과정에서 불안정한 매개변수 갱신과 수치적 발산(Numerical Divergence)이 발생할 가능성을 감소시킨다.

Adam, AdamW 및 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 같은 최적화 알고리즘(Optimization Algorithm)을 사용하여 모델 매개변수(Model Parameter)를 갱신할 수 있다. 학습률(Learning Rate)은 학습 안정성(Training Stability)과 수렴 속도(Convergence Speed)에 상당한 영향을 미친다. 학습률 스케줄링(Learning Rate Scheduling), 점진적 워밍업(Gradual Warm-up) 및 검증 기반 학습률 감소(Validation-Based Learning Rate Reduction)는 최적화 동작을 개선할 수 있다. 이러한 구성은 모델 크기(Model Size), 데이터셋 특성(Dataset Characteristic) 및 관측된 학습 동역학(Training Dynamics)에 따라 선택되어야 한다.

정규화 기법(Regularization Technique)은 Seq2Seq 모델이 전이 가능한 변환 패턴(Transferable Transformation Pattern)을 학습하지 못하고 학습 시퀀스 쌍을 단순히 암기하는 것을 방지하는 데 도움이 된다. 드롭아웃(Dropout)은 적절한 경우 임베딩 계층, 중간 표현(Intermediate Representation) 및 순환 계층 연결(Recurrent Layer Connection)에 적용할 수 있다. 가중치 감쇠(Weight Decay)와 레이블 평활화(Label Smoothing)는 추가적인 정규화 방법을 제공한다. 그러나 과도한 정규화는 정확한 시퀀스 생성에 필요한 상세한 문맥 정보를 보존하는 모델의 능력을 저하시킬 수 있다.

효과적인 학습 파이프라인(Training Pipeline)은 계산 효율성(Computational Efficiency)도 고려해야 한다. 유사한 길이의 시퀀스를 동일한 배치로 그룹화하면 패딩의 양을 감소시키고 하드웨어 활용률(Hardware Utilization)을 향상시킬 수 있다. 전체 토큰 개수를 기반으로 하는 동적 배치 구성(Dynamic Batching)은 고정된 샘플 개수를 사용하는 방식보다 일관된 메모리 사용량(Memory Consumption)을 제공할 수 있다. 하드웨어와 모델 구현에서 지원되는 경우 혼합 정밀도 학습(Mixed-Precision Training)과 기울기 누적(Gradient Accumulation)을 통해 자원 활용 효율성(Resource Utilization)을 더욱 향상시킬 수 있다.

학습(Training)과 검증(Validation) 절차는 명확하게 분리되어야 한다. 학습 과정에서는 순전파 연산(Forward Computation), 손실 계산(Loss Calculation), 기울기 전파(Gradient Propagation) 및 최적화 단계(Optimizer Step)를 통해 모델 매개변수가 갱신된다. 검증 과정에서는 매개변수 갱신이 비활성화되며, 드롭아웃과 같은 정규화 계층(Regularization Layer)은 평가 모드(Evaluation Mode)에서 동작한다. 이러한 분리는 일반화 성능(Generalization Performance)에 대한 더욱 신뢰할 수 있는 추정치를 제공하고 과적합(Overfitting)과 수렴 상태를 체계적으로 모니터링할 수 있도록 한다.

검증 과정에서는 교사 강요 기반 예측 성능(Teacher-Forced Prediction Performance)과 독립적으로 생성된 출력 시퀀스를 모두 평가해야 한다. 교사 강요 기반 평가에서는 디코더에 올바른 이전 목표 요소가 제공되기 때문에 낮은 검증 교차 엔트로피(Validation Cross-Entropy)가 반드시 높은 자기회귀 생성 품질(Autoregressive Generation Quality)을 의미하지는 않는다. 자유 실행 디코딩(Free-Running Decoding)은 실제 추론 조건에서 오류 누적(Error Accumulation), 시퀀스 종료 동작(Sequence Termination Behavior) 및 생성된 출력의 일관성에 관한 추가적인 평가 근거를 제공한다.

평가 지표(Evaluation Metric)는 목표 응용 분야(Target Application)에 따라 선택되어야 한다. 교차 엔트로피(Cross-Entropy)와 혼란도(Perplexity)는 확률적 예측 품질(Probabilistic Prediction Quality)의 여러 측면을 측정하며, BLEU와 ROUGE는 번역 및 요약 작업에서 일반적으로 사용된다. 완전 일치(Exact Match), 편집 거리(Edit Distance) 및 기능적 정확성(Functional Correctness)은 구조화된 시퀀스 생성(Structured Sequence Generation)에 적합할 수 있다. 연속 출력 응용 분야에서는 일반적으로 수치적 예측 정확도(Numerical Prediction Accuracy)를 반영하는 회귀 평가 지표(Regression Metric) 또는 확률적 예측 지표(Probabilistic Forecasting Measure)가 요구된다.

어텐션 기반 Seq2Seq 학습(Attention-Based Seq2Seq Training)은 여러 인코더 은닉 상태에 대한 직접적인 계산 연결(Computational Connection)을 도입함으로써 인코더와 디코더 사이의 기울기 흐름을 확장한다. 어텐션 점수 계산 매개변수(Attention Scoring Parameter)는 나머지 모델 매개변수와 함께 공동으로 최적화된다. 모델은 시퀀스 쌍에 반복적으로 노출되면서 특정 목표 요소를 예측하는 데 유용한 정보를 제공하는 원본 위치(Source Position)에 더 높은 관련성(Relevance)을 부여하도록 학습한다.

모델 체크포인트 저장(Model Checkpointing)은 학습 진행 상태(Training Progress)를 보존하고 배포(Deployment)에 적합한 모델을 선택하기 위해 필수적이다. 체크포인트(Checkpoint)에는 모델 매개변수, 최적화 알고리즘 상태(Optimizer State), 학습률 스케줄러 상태(Learning Rate Scheduler State) 및 학습 재개(Training Resumption)에 필요한 정보가 포함될 수 있다. 최고 성능 체크포인트(Best-Performing Checkpoint)는 마지막 학습 에포크(Final Training Epoch)가 반드시 가장 신뢰할 수 있는 시퀀스 생성 성능을 제공한다고 가정하는 대신 사전에 정의된 검증 기준(Validation Criterion)을 사용하여 선택해야 한다.

체계적인 오류 분석(Systematic Error Analysis)은 Seq2Seq 학습을 개선하기 위한 중요한 정보를 제공한다. 일반적인 실패 패턴(Failure Pattern)에는 조기 시퀀스 종료(Premature Sequence Termination), 과도한 반복(Excessive Repetition), 원본 정보 누락(Missing Source Information), 잘못된 순서(Incorrect Ordering) 및 긴 시퀀스에서의 정확도 저하(Accuracy Degradation)가 포함된다. 서로 다른 입력 길이(Input Length)와 데이터 범주(Data Category)에 걸쳐 이러한 오류를 분석하면 데이터셋 준비, 모델 용량(Model Capacity), 학습 목적 함수(Training Objective) 또는 디코딩 구성(Decoding Configuration) 중 어느 부분에서 개선이 필요한지 판단하는 데 도움이 된다.

연속 시퀀스 변환(Continuous Sequence Transformation) 작업에서 디코더는 범주형 토큰 분포(Categorical Token Distribution) 대신 수치값을 생성할 수 있다. 시계열 예측과 로보틱스(Robotics)에서 학습 목적 함수는 평균 제곱 오차(Mean Squared Error, MSE), 평균 절대 오차(Mean Absolute Error, MAE) 또는 확률적 가능도 함수(Probabilistic Likelihood Function)를 포함할 수 있다. 추가적인 목적 함수는 시간적 일관성(Temporal Consistency)과 응용 분야별 물리적 제약조건(Application-Specific Physical Constraint)을 통합할 수 있지만, 그 효과는 시스템의 실제 운영 요구사항(Operational Requirement)을 기준으로 평가되어야 한다.

성공적인 Seq2Seq 학습은 궁극적으로 데이터 표현(Data Representation), 인코더-디코더 아키텍처, 조건부 예측 목적 함수(Conditional Prediction Objective), 최적화 전략(Optimization Strategy) 및 평가 절차의 유기적인 설계에 의존한다. 모델은 개별 목표 요소를 예측하는 것뿐만 아니라 실제 추론 조건(Realistic Inference Condition)에서 일관성 있는 시퀀스(Coherent Sequence)를 생성하는 방법도 학습해야 한다. 이러한 원리는 이후 교사 강요(Teacher Forcing), 디코딩 전략(Decoding Strategy), 어텐션 메커니즘(Attention Mechanism) 및 고급 시퀀스 생성 아키텍처(Advanced Sequence Generation Architecture)를 학습하기 위한 기반을 제공한다.

## 04.03 Teacher Forcing [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

교사 강요(Teacher Forcing)는 시퀀스 투 시퀀스(Sequence-to-Sequence, Seq2Seq) 모델과 기타 자기회귀 시퀀스 생성 아키텍처(Autoregressive Sequence Generation Architecture)에서 널리 사용되는 지도 학습 전략(Supervised Training Strategy)이다. 기본 원리는 학습 과정에서 디코더(Decoder)에 자신의 이전 예측값 대신 올바른 이전 목표 요소(Previous Target Element)를 제공하는 것이다. 이러한 접근 방식은 신뢰할 수 있는 조건 정보(Conditioning Information)를 확립하고 연속적인 출력 요소 사이의 의존성(Dependency) 학습을 촉진한다.

전통적인 인코더-디코더 아키텍처(Encoder-Decoder Architecture)에서 인코더(Encoder)는 입력 시퀀스(Input Sequence)를 내부 표현(Internal Representation)으로 변환하고, 디코더는 이에 대응하는 목표 시퀀스(Target Sequence)를 생성한다. 각각의 디코딩 단계(Decoding Step)는 인코딩된 정보(Encoded Information), 디코더 내부 상태(Internal Decoder State) 및 이전 출력 요소(Preceding Output Element)에 의존한다. 따라서 이전 예측의 품질은 후속 예측의 정확도(Accuracy)와 일관성(Consistency)에 직접적인 영향을 미칠 수 있다.

교사 강요를 사용하지 않는 경우 디코더는 학습 과정에서 자신이 생성한 출력을 다음 디코딩 단계의 입력으로 사용할 수 있다. 초기에는 모델 매개변수(Model Parameter)가 최적화되지 않은 상태이므로 초기 예측(Early Prediction)이 잘못되는 경우가 많다. 이러한 잘못된 예측은 후속 연산에 추가적인 불확실성(Uncertainty)을 발생시킬 수 있으며, 최적화 초기 단계에서 디코더가 의미 있는 순차적 관계(Sequential Relationship)를 학습하는 것을 어렵게 만든다.

교사 강요는 이전에 생성된 요소를 이에 대응하는 실제 정답 목표 요소(Ground-Truth Target Element)로 대체함으로써 이러한 문제를 해결한다. 따라서 디코더는 이전 예측의 정확성 여부와 관계없이 정확한 이력 정보(Historical Information)를 제공받는다. 이러한 메커니즘(Mechanism)은 모델이 자체적인 생성 오류(Generation Error)의 누적된 영향을 즉각적으로 경험하지 않으면서 조건부 예측 관계(Conditional Prediction Relationship)의 학습에 집중할 수 있도록 한다.

영어 문장을 이에 대응하는 한국어 문장으로 변환하는 기계 번역(Machine Translation) 작업을 고려할 수 있다. 학습 과정에서 디코더는 각 디코딩 단계마다 올바른 이전 한국어 토큰(Token)을 제공받는다. 모델이 잘못된 토큰을 예측하더라도 다음 디코더 입력(Decoder Input)은 잘못된 예측값이 아니라 참조 번역문(Reference Translation)으로부터 획득된다. 이를 통해 전체 시퀀스에 걸쳐 일관된 학습 환경(Consistent Learning Environment)이 제공된다.

교사 강요를 구현하려면 디코더 입력(Decoder Input)과 예측 목표(Prediction Target) 사이의 적절한 정렬(Alignment)이 필요하다. 디코더 입력 시퀀스(Decoder Input Sequence)는 일반적으로 목표 시퀀스를 한 위치만큼 이동시키고 시퀀스 시작 토큰(Beginning-of-Sequence Token)을 삽입하여 구성한다. 이에 대응하는 예측 목표는 원래의 목표 요소와 그 뒤에 배치된 시퀀스 종료 토큰(End-of-Sequence Token)을 포함하며, 이를 통해 모델은 콘텐츠 생성(Content Generation)과 시퀀스 종료(Sequence Termination)를 모두 학습한다.

확률론적 관점(Probabilistic Perspective)에서 교사 강요는 각각의 예측 출력 요소를 실제 이전 목표 요소와 입력 시퀀스에 조건화함으로써 최대 가능도 추정(Maximum Likelihood Estimation, MLE)을 지원한다. 전체 목표 시퀀스의 조건부 확률(Conditional Probability)은 개별 예측 확률(Individual Prediction Probability)로 분해된다. 이러한 공식화(Formulation)는 모델이 관측된 학습 시퀀스(Observed Training Sequence)를 사용하여 자기회귀 확률 분포(Autoregressive Probability Distribution)를 학습할 수 있도록 한다.

이산 시퀀스 생성(Discrete Sequence Generation)의 경우 범주형 교차 엔트로피(Categorical Cross-Entropy)가 교사 강요 기반 학습 목적 함수(Training Objective)로 일반적으로 사용된다. 각 디코딩 단계에서 예측된 확률 분포(Predicted Probability Distribution)는 이에 대응하는 실제 정답 목표 토큰(Ground-Truth Target Token)과 비교된다. 계산된 손실(Loss)은 유효한 시퀀스 위치(Valid Sequence Position) 전반에 걸쳐 집계되며, 관련 없는 위치가 매개변수 최적화(Parameter Optimization)에 영향을 미치지 않도록 패딩 요소(Padding Element)는 마스킹(Masking)을 통해 제외된다.

교사 강요의 주요 장점 중 하나는 학습 안정성(Training Stability)의 향상이다. 올바른 이전 목표 요소를 제공함으로써 부정확한 중간 예측(Intermediate Prediction)과 관련된 불확실성을 감소시킨다. 이를 통해 디코더는 사용 가능한 학습 데이터(Training Data)로부터 더욱 효과적으로 학습할 수 있으며, 일반적으로 수렴(Convergence)이 가속화된다. 특히 모델이 복잡한 구조적 의존성(Structural Dependency)이나 의미적 의존성(Semantic Dependency)을 포함하는 긴 시퀀스를 생성해야 하는 경우 이러한 장점이 중요하다.

교사 강요는 순환 신경망(Recurrent Neural Network, RNN)의 기울기 전파 과정(Gradient Propagation Process)에도 영향을 미친다. 이전 목표 요소가 외부에서 제공되더라도 디코더 은닉 상태(Decoder Hidden State)는 이전 순환 연산(Recurrent Computation)에 계속 의존한다. 따라서 시간 역전파(Backpropagation Through Time, BPTT)는 디코딩 단계 전반에 걸쳐 기울기(Gradient)를 지속적으로 전파하며, 이를 통해 모델은 시간적 의존성(Temporal Dependency)을 학습하고 인코더와 디코더를 공동으로 최적화할 수 있다.

이러한 장점에도 불구하고 교사 강요는 노출 편향(Exposure Bias)이라고 불리는 학습 조건(Training Condition)과 추론 조건(Inference Condition) 사이의 근본적인 불일치(Discrepancy)를 발생시킨다. 학습 과정에서 디코더는 올바른 이전 목표 요소를 제공받지만, 추론 과정에서는 일반적으로 이러한 요소를 사용할 수 없다. 대신 디코더는 부정확한 정보나 예상하지 못한 패턴(Unexpected Pattern)을 포함할 수 있는 자체적인 이전 생성 출력을 조건으로 활용하여 후속 예측을 수행해야 한다.

노출 편향은 연속적인 디코딩 단계에 걸쳐 예측 오류(Prediction Error)가 누적될 때 특히 심각한 문제가 된다. 시퀀스의 초기 단계에서 생성된 잘못된 출력은 디코더가 사용할 수 있는 문맥 정보(Contextual Information)를 변화시키고 추가적인 오류가 발생할 가능성을 증가시킬 수 있다. 생성된 시퀀스의 길이가 증가함에 따라 이러한 편차(Deviation)는 의미적 불일치(Semantic Inconsistency), 반복 패턴(Repetitive Pattern) 또는 잘못된 시퀀스 종료(Incorrect Sequence Termination)를 발생시킬 수 있다.

교사 강요 비율(Teacher Forcing Ratio)은 학습 과정에서 실제 정답 목표 요소가 제공되는 빈도를 제어하기 위해 도입될 수 있다. 비율이 1이면 디코더는 항상 올바른 이전 목표 요소를 제공받으며, 비율이 0이면 항상 자신의 이전 예측값을 제공받는다. 중간 비율(Intermediate Ratio)을 사용하면 학습 과정에서 실제 정답 기반 조건화(Ground-Truth Conditioning)와 모델 생성 기반 조건화(Model-Generated Conditioning)를 결합할 수 있다.

교사 강요 비율의 선택은 아키텍처(Architecture), 데이터셋 특성(Dataset Characteristic), 시퀀스 길이(Sequence Length) 및 목표 응용 분야(Target Application)에 따라 달라진다. 높은 비율은 일반적으로 초기 학습 과정에서 더욱 안정적인 조건 정보를 제공하는 반면, 낮은 비율은 모델이 추론 과정에서 발생하는 것과 유사한 예측 오류에 노출되도록 한다. 그러나 교사 강요 비율을 감소시키는 것이 반드시 성능 향상(Performance Improvement)으로 이어지는 것은 아니므로 신중한 실험적 평가(Experimental Evaluation)가 필요하다.

스케줄 샘플링(Scheduled Sampling)은 학습 과정 전반에 걸쳐 교사 강요 비율을 점진적으로 변경함으로써 이러한 개념을 확장한다. 초기 학습 단계(Initial Training Stage)에서 디코더는 주로 올바른 목표 요소를 제공받는다. 학습이 진행됨에 따라 모델이 생성한 예측값(Model-Generated Prediction)을 사용하는 확률이 증가하며, 이를 통해 디코더는 더욱 다양한 이력 문맥(Historical Context)을 경험하고 예측 오류로부터 복구하는 능력(Error Recovery Capability)을 잠재적으로 향상시킬 수 있다.

선형 감소(Linear Decay), 지수적 감소(Exponential Decay) 및 역 시그모이드 스케줄(Inverse Sigmoid Schedule)을 포함하는 여러 스케줄링 접근 방식(Scheduling Approach)을 사용할 수 있다. 이러한 접근 방식은 학습 과정에서 실제 정답 기반 조건화 확률이 얼마나 빠르게 감소하는지를 결정한다. 그러나 스케줄 샘플링은 기존의 최대 가능도 학습 목적 함수(Maximum Likelihood Training Objective)를 변경하고 일관되지 않은 입력-목표 관계(Input-Target Relationship)를 발생시킬 수 있으므로 모든 시퀀스 생성 작업에서 그 효과가 보장되는 것은 아니다.

노출 편향을 해결하기 위한 대안적인 접근 방식에는 교수 강요(Professor Forcing), 시퀀스 수준 최적화(Sequence-Level Optimization) 및 교란된 목표 이력(Perturbed Target History)을 활용한 학습이 포함된다. 교수 강요는 적대적 학습(Adversarial Learning)을 통해 교사 강요 조건(Teacher-Forced Condition)과 자유 실행 조건(Free-Running Condition)에서의 순환 상태 동역학(Recurrent State Dynamics)을 정렬하고자 한다. 시퀀스 수준 최적화는 완전히 생성된 시퀀스의 특성을 직접적으로 고려하지만, 이러한 접근 방식은 추가적인 계산 복잡성(Computational Complexity)과 최적화 복잡성(Optimization Complexity)을 발생시킨다.

구현 관점(Implementation Perspective)에서 교사 강요는 디코더 입력, 예측 목표 및 시퀀스 경계(Sequence Boundary) 사이의 명시적인 조정을 요구한다. 순환 아키텍처(Recurrent Architecture)에서 학습 루프(Training Loop)는 각 디코딩 단계마다 실제 정답 토큰(Ground-Truth Token) 또는 예측 토큰(Predicted Token) 중 하나를 선택할 수 있다. 선택된 토큰은 임베딩 표현(Embedding Representation)으로 변환되며, 갱신된 순환 은닉 상태(Recurrent Hidden State)와 함께 디코더에 제공된다.

트랜스포머 기반 인코더-디코더 아키텍처(Transformer-Based Encoder-Decoder Architecture)에서는 이동된 목표 시퀀스(Shifted Target Sequence)가 학습 과정에서 병렬로 처리되므로 교사 강요를 더욱 효율적으로 구현할 수 있다. 인과적 어텐션 마스크(Causal Attention Mask)는 각 목표 위치가 이후의 목표 요소에 접근하는 것을 방지한다. 이를 통해 자기회귀 예측 목적 함수(Autoregressive Prediction Objective)를 유지하면서 목표 위치 전반에 걸친 병렬 연산(Parallel Computation)이 가능해지며, 순환 디코딩(Recurrent Decoding)과 비교하여 학습 효율성(Training Efficiency)이 크게 향상된다.

검증 절차(Validation Procedure)는 교사 강요 기반 평가(Teacher-Forced Evaluation)와 자유 실행 평가(Free-Running Evaluation)를 구분해야 한다. 교사 강요 기반 평가는 올바른 이전 목표 요소를 사용할 수 있는 조건에서 조건부 예측 성능(Conditional Prediction Performance)을 측정한다. 자유 실행 평가는 실제 정답 목표 이력을 제공하지 않고 전체 시퀀스를 생성함으로써 추론 동작(Inference Behavior), 오류 누적(Error Accumulation) 및 시퀀스 생성 품질(Sequence Generation Quality)에 대한 더욱 현실적인 평가를 제공한다.

교사 강요는 시계열 예측(Time-Series Forecasting), 궤적 예측(Trajectory Prediction) 및 로봇 동작 생성(Robotic Motion Generation)을 포함하는 연속 시퀀스 예측(Continuous Sequence Prediction) 작업에도 적용할 수 있다. 디코더는 이산적인 실제 정답 토큰 대신 실제 이전 수치 관측값(Numerical Observation)이나 참조 상태(Reference State)를 제공받는다. 그러나 자율 추론(Autonomous Inference) 과정에서 모델은 자신의 예측 수치값(Predicted Numerical Value)을 사용해야 할 수 있으며, 이로 인해 예측 오류 누적과 관련된 유사한 문제가 발생한다.

공학적 응용 분야(Engineering Application)에서 교사 강요의 효과는 일관된 학습 조건에서 서로 다른 조건화 전략(Conditioning Strategy)을 비교하는 통제 실험(Controlled Experiment)을 통해 평가해야 한다. 관련 측정 항목에는 수렴 속도(Convergence Speed), 검증 손실(Validation Loss), 시퀀스 생성 정확도(Sequence Generation Accuracy), 장기 예측 오차(Long-Horizon Prediction Error) 및 계산 비용(Computational Cost)이 포함된다. 이러한 비교는 학습 안정성의 향상이 신뢰할 수 있는 운영 성능(Operational Performance)으로 이어지는지 판단하는 데 도움이 된다.

교사 강요는 지도 기반 시퀀스 학습(Supervised Sequence Learning)과 자기회귀 생성(Autoregressive Generation) 사이의 중요한 연결 관계를 확립한다. 주요 장점은 학습 과정에서 조건부 예측(Conditional Prediction)을 단순화할 수 있다는 것이며, 주요 한계는 관측된 목표 이력(Observed Target History)과 추론 과정에서 생성된 이력(Generated History) 사이의 차이에서 발생한다. 이러한 상충 관계(Trade-Off)에 대한 이해는 강건한 디코딩 전략(Robust Decoding Strategy)과 고급 Seq2Seq 학습 절차(Advanced Seq2Seq Training Procedure)를 설계하기 위한 필수적인 기반을 제공한다.

## 04.04 Inference Strategies

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

추론 전략(Inference Strategy)은 학습된 시퀀스 투 시퀀스(Sequence-to-Sequence, Seq2Seq) 모델이 예측된 확률 분포(Predicted Probability Distribution)를 실제 출력 시퀀스(Output Sequence)로 변환하는 방식을 결정한다. 추론 과정에서 디코더(Decoder)는 일반적으로 실제 정답 목표 요소(Ground-Truth Target Element)에 접근할 수 없으며, 인코딩된 입력(Encoded Input)과 이전에 생성된 요소를 기반으로 출력을 생성해야 한다. 선택된 디코딩 전략(Decoding Strategy)은 생성 정확도(Generation Accuracy), 다양성(Diversity), 계산 효율성(Computational Efficiency) 및 시퀀스 일관성(Sequence Consistency)에 직접적인 영향을 미친다.

자기회귀 시퀀스 생성(Autoregressive Sequence Generation)에서 디코더는 각 디코딩 단계(Decoding Step)마다 가능한 출력 요소에 대한 조건부 확률 분포(Conditional Probability Distribution)를 생성한다. 선택된 요소는 후속 예측에 사용되는 이력 문맥(Historical Context)의 일부가 된다. 따라서 디코딩(Decoding)은 단순히 독립적인 분류 결정(Classification Decision)의 집합이 아니라, 이전 선택이 전체 출력의 품질과 구조에 영향을 미치는 순차적 의사결정 과정(Sequential Decision-Making Process)이다.

디코딩의 이론적 목적은 일반적으로 입력 시퀀스(Input Sequence)가 주어졌을 때 가장 높은 조건부 확률(Conditional Probability)을 가지는 출력 시퀀스를 식별하는 것이다. 그러나 가능한 시퀀스의 개수는 시퀀스 길이(Sequence Length)와 어휘 집합 크기(Vocabulary Size)에 따라 기하급수적으로 증가한다. 가능한 모든 조합을 완전 탐색(Exhaustive Search) 방식으로 평가하는 것은 일반적으로 계산 측면에서 실용적이지 않으므로, 근사 탐색(Approximate Search)과 확률적 선택 방법(Probabilistic Selection Method)이 실제 Seq2Seq 추론에서 필수적이다.

탐욕적 디코딩(Greedy Decoding)은 자기회귀 시퀀스 생성에서 사용되는 가장 단순한 추론 전략이다. 각 디코딩 단계에서 디코더는 가장 높은 예측 조건부 확률(Predicted Conditional Probability)을 가진 토큰(Token)을 선택한다. 선택된 토큰은 이후 다음 디코딩 단계의 입력으로 제공된다. 이러한 과정은 시퀀스 종료 토큰(End-of-Sequence Token)이 생성되거나 사전에 정의된 최대 출력 길이(Maximum Output Length) 또는 기타 종료 조건(Stopping Condition)에 도달할 때까지 계속된다.

탐욕적 디코딩의 주요 장점은 계산 효율성과 구현의 단순성(Implementation Simplicity)이다. 하나의 후보 시퀀스(Candidate Sequence)만 유지하므로 상대적으로 제한된 추가 메모리(Additional Memory)와 탐색 연산(Search Computation)만을 요구한다. 따라서 탐욕적 디코딩은 예측 가능한 추론 동작(Predictable Inference Behavior)과 낮은 생성 지연 시간(Generation Latency)이 중요한 실시간 응용 분야(Real-Time Application), 자원 제약 환경(Resource-Constrained Environment) 및 기준 성능 평가(Baseline Evaluation)에 특히 적합하다.

그러나 각각의 개별 단계에서 가장 높은 확률의 토큰을 선택하는 것이 반드시 가장 높은 확률을 가진 전체 시퀀스를 생성하는 것은 아니다. 국소적으로 최적인 예측(Locally Optimal Prediction)은 가능한 모든 후속 시퀀스의 확률이 상대적으로 낮은 상태로 이어질 수 있다. 탐욕적 디코딩은 이전 결정을 재검토할 수 없으므로 예측 오류 누적(Accumulated Prediction Error), 조기 시퀀스 종료(Premature Sequence Termination) 및 전역적으로 최적이 아닌 출력 시퀀스(Globally Suboptimal Output Sequence)에 취약하다.

예를 들어, 기계 번역(Machine Translation) 디코더는 초기 디코딩 단계에서 특정 단어에 가장 높은 확률을 할당할 수 있다. 해당 단어가 현재 문맥(Immediate Context)에서는 적절하게 보이더라도, 확률이 약간 낮은 대안 단어(Alternative Word)가 더욱 자연스럽고 정확한 후속 문장을 구성할 수 있다. 탐욕적 디코딩은 초기 선택이 이루어진 이후 이러한 대안을 탐색할 수 없으므로 전체 번역 품질(Translation Quality)이 저하될 수 있다.

빔 탐색(Beam Search)은 디코딩 과정 전반에 걸쳐 여러 후보 시퀀스를 유지함으로써 이러한 한계를 해결한다. 각 단계에서 가장 높은 확률을 가진 토큰만 유지하는 대신, 빔 탐색은 사전에 정의된 개수의 유망한 부분 시퀀스(Promising Partial Sequence)를 보존한다. 이러한 개수를 빔 너비(Beam Width)라고 한다. 유지된 각각의 후보는 더욱 우수한 전체 출력 시퀀스를 생성할 가능성이 있는 대안적인 생성 경로(Alternative Generation Path)를 나타낸다.

각 디코딩 단계에서 디코더는 가능한 다음 토큰을 사용하여 유지된 후보 시퀀스를 확장한다. 확장된 후보는 누적 조건부 확률 점수(Accumulated Conditional Probability Score)에 따라 평가되며, 가장 높은 점수를 가진 후보들만 후속 확장(Subsequent Expansion)을 위해 유지된다. 이러한 반복 과정(Iterative Process)을 통해 빔 탐색은 완전 열거(Exhaustive Enumeration)에 필요한 계산 비용을 피하면서 시퀀스 탐색 공간(Sequence Search Space)의 더욱 넓은 영역을 탐색한다.

후보 시퀀스 점수(Candidate Sequence Score)는 일반적으로 조건부 토큰 확률(Conditional Token Probability)의 로그값을 합산하여 계산한다. 로그 기반 점수 계산(Logarithmic Scoring)은 확률의 곱셈을 덧셈으로 변환하고 긴 시퀀스를 평가할 때 수치적 안정성(Numerical Stability)을 향상시킨다. 각각의 후보는 누적 점수(Accumulated Score), 생성된 토큰 이력(Generated Token History) 및 이에 대응하는 디코더 상태(Decoder State)를 유지한다. 후보 시퀀스의 순서가 재정렬되거나 가지치기(Pruning)가 수행될 때 이러한 구성요소 사이의 대응 관계가 정확하게 유지되어야 한다.

빔 탐색에서 중요한 고려사항 중 하나는 시퀀스 길이가 누적 확률 점수(Accumulated Probability Score)에 미치는 영향이다. 추가적인 토큰 로그 확률(Token Log-Probability)은 일반적으로 0 이하이므로 긴 시퀀스는 더 낮은 원시 점수(Raw Score)를 받는 경향이 있다. 길이 정규화(Length Normalization)와 길이 페널티(Length Penalty)는 짧은 출력에 대한 이러한 선호도를 감소시킬 수 있다. 그러나 과도한 길이 보정(Length Compensation)은 불필요하게 길거나 반복적인 시퀀스의 생성을 유도할 수 있으므로 관련 설정을 신중하게 선택해야 한다.

빔 너비는 탐색 범위(Search Coverage)와 계산 비용(Computational Cost) 사이의 중요한 상충 관계(Trade-Off)를 나타낸다. 동일한 점수 계산 및 종료 규칙(Termination Rule)이 적용되는 경우 빔 너비가 1인 빔 탐색은 일반적으로 탐욕적 디코딩과 동일하다. 빔 너비를 증가시키면 더욱 많은 대안 시퀀스(Alternative Sequence)를 탐색할 수 있지만, 메모리 요구사항(Memory Requirement)과 디코더 연산량(Decoder Computation)도 증가한다. 또한 더 넓은 빔 너비가 반드시 의미적 정확성(Semantic Correctness)이나 작업별 생성 품질(Task-Specific Generation Quality)을 향상시키는 것은 아니다.

빔 탐색의 종료 메커니즘(Termination Mechanism)은 활성 후보(Active Candidate)와 완료된 시퀀스(Completed Sequence)를 구분해야 한다. 시퀀스 종료 토큰을 생성한 후보는 일반적으로 완료된 것으로 표시되며 더 이상 확장되지 않는다. 충분한 개수의 완료 후보가 확보되거나 유효한 점수 기반 종료 기준(Score-Based Stopping Criterion)이 충족되거나 최대 디코딩 길이(Maximum Decoding Length)에 도달하면 탐색을 종료할 수 있다. 최종 출력은 설정된 순위 결정 기준(Ranking Criterion)에 따라 선택된다.

효율적인 빔 탐색 구현(Beam Search Implementation)을 위해서는 후보 텐서(Candidate Tensor), 디코더 은닉 상태(Decoder Hidden State) 및 누적 점수를 신중하게 관리해야 한다. 순환 아키텍처(Recurrent Architecture)에서는 선택된 부모 후보(Parent Candidate)에 따라 은닉 상태(Hidden State)와 LSTM 셀 상태(Cell State)를 재정렬해야 한다. 트랜스포머 아키텍처(Transformer Architecture)에서는 캐시된 어텐션 키와 값(Cached Attention Keys and Values)도 이에 대응하는 빔과 정확하게 정렬되어야 한다. 잘못된 상태 관리(State Management)는 탐색 알고리즘이 수학적으로 올바르게 보이더라도 유효하지 않은 예측을 발생시킬 수 있다.

빔 탐색은 탐욕적 디코딩보다 더욱 광범위한 탐색을 제공하지만, 여전히 근사 탐색 전략(Approximate Search Strategy)이다. 후보 가지치기(Candidate Pruning)는 더 우수한 전체 출력을 생성할 가능성이 있는 부분 시퀀스를 제거할 수 있다. 또한 모델의 확률 분포(Model Probability Distribution)에서 가장 높은 점수를 가진 시퀀스가 반드시 가장 유용하거나 정확한 응답에 해당하는 것은 아니다. 따라서 탐색 품질(Search Quality)과 모델 품질(Model Quality)은 서로 관련되어 있지만 구분되는 특성으로 평가되어야 한다.

샘플링 방법(Sampling Method)은 항상 가장 높은 점수를 가진 후보를 유지하는 대신 확률적으로 출력 요소를 선택하는 대안적인 추론 패러다임(Inference Paradigm)을 제공한다. 각 디코딩 단계에서 토큰은 디코더 출력(Decoder Output)으로부터 도출된 확률 분포에 따라 샘플링된다. 이러한 확률적 선택 메커니즘(Stochastic Selection Mechanism)은 모델이 동일한 입력에 대해 서로 다른 시퀀스를 생성할 수 있도록 하며, 여러 출력이 유효하거나 바람직한 결과로 간주될 수 있는 응용 분야를 지원한다.

범주형 샘플링(Categorical Sampling)은 예측된 확률에 따라 토큰을 직접 선택한다. 높은 확률을 가진 토큰은 선택될 가능성이 더 높지만, 낮은 확률을 가진 토큰도 선택 가능한 결과로 남아 있다. 이러한 접근 방식은 모델의 원래 조건부 확률 분포(Original Conditional Probability Distribution)를 유지하지만, 때때로 확률 분포의 저확률 영역(Low-Probability Region)에서 부적절한 토큰을 선택하여 일관성이 부족하거나 예측하기 어려운 시퀀스를 생성할 수 있다.

온도 조정(Temperature Scaling)은 샘플링 이전에 출력 로짓(Output Logit)을 양의 온도값(Positive Temperature Value)으로 나누어 확률 분포를 변경한다. 온도가 1보다 낮으면 일반적으로 높은 확률의 토큰을 선호하는 더욱 뾰족한 확률 분포(Sharper Probability Distribution)가 생성되며, 온도가 1보다 높으면 다양성을 증가시키는 더욱 평탄한 확률 분포(Flatter Probability Distribution)가 생성된다. 따라서 온도는 예측 가능한 생성(Predictable Generation)과 탐색적 출력 동작(Exploratory Output Behavior) 사이의 균형을 제어하는 메커니즘을 제공한다.

상위 K개 샘플링(Top-k Sampling)은 토큰 선택 범위를 가장 높은 예측 확률을 가진 사전에 정의된 개수의 후보로 제한한다. 나머지 모든 토큰의 확률은 제외되며, 유지된 후보의 확률은 샘플링 이전에 정규화(Normalization)된다. 이러한 접근 방식은 확률적 생성(Stochastic Generation)을 유지하면서 극도로 낮은 확률을 가진 토큰이 선택될 가능성을 감소시킨다. 그러나 고정된 후보 개수(Fixed Candidate Count)는 디코딩 단계마다 변화하는 예측 불확실성(Prediction Uncertainty)에 효과적으로 적응하지 못할 수 있다.

상위 P 샘플링(Top-p Sampling)이라고도 불리는 핵 샘플링(Nucleus Sampling)은 누적 확률(Cumulative Probability)이 사전에 정의된 임계값(Threshold)에 도달하는 최소 토큰 집합을 동적으로 선택함으로써 이러한 한계를 해결한다. 모델의 예측 신뢰도(Prediction Confidence)가 높은 경우 후보 집합(Candidate Set)은 소수의 토큰만 포함할 수 있다. 확률 분포의 불확실성이 높은 경우에는 후보 집합이 확장될 수 있다. 이러한 적응형 메커니즘(Adaptive Mechanism)은 생성 다양성(Generation Diversity)과 정합성(Coherence)을 유연하게 제어할 수 있도록 한다.

온도 조정(Temperature Scaling), 상위 K개 샘플링(Top-k Sampling) 및 상위 P 샘플링(Top-p Sampling)은 더욱 유연한 추론 구성(Inference Configuration)을 구축하기 위해 결합될 수 있다. 이러한 기법의 결합 효과(Combined Effect)는 확률 분포 변환(Distribution Transformation), 후보 필터링(Candidate Filtering) 및 확률 정규화(Probability Normalization)의 적용 순서에 따라 달라진다. 지나치게 제한적인 구성은 반복적이거나 거의 결정론적인 출력(Deterministic Output)을 생성할 수 있는 반면, 지나치게 허용적인 구성은 의미적 불일치(Semantic Inconsistency), 사실적 오류(Factual Error) 및 바람직하지 않은 변동성(Undesirable Variation)을 증가시킬 수 있다.

추론 전략의 선택은 목표 응용 분야(Target Application)의 특성을 반영해야 한다. 기계 번역과 구조화된 시퀀스 변환(Structured Sequence Transformation)은 결정론적 디코딩(Deterministic Decoding)이나 탐색 기반 디코딩(Search-Based Decoding)의 이점을 얻는 경우가 많으며, 대화 시스템(Dialogue System)과 창의적 생성(Creative Generation)은 더욱 높은 출력 다양성(Output Diversity)을 요구할 수 있다. 코드 생성(Code Generation)은 여러 샘플링 후보를 생성한 후 기능적 검증(Functional Verification)을 수행할 수 있으며, 연속 궤적 예측(Continuous Trajectory Prediction)은 확률 분포를 고려한 샘플링(Distribution-Aware Sampling)과 물리적 실현 가능성 제약조건(Physical Feasibility Constraint)을 요구할 수 있다.

추론 전략의 평가(Evaluation)는 생성 품질(Generation Quality)과 운영 성능(Operational Performance)을 모두 고려해야 한다. 관련 측정 항목에는 시퀀스 정확도(Sequence Accuracy), BLEU, ROUGE, 완전 일치(Exact Match), 기능적 정확성(Functional Correctness), 출력 다양성, 추론 지연 시간(Inference Latency), 메모리 사용량(Memory Consumption) 및 처리량(Throughput)이 포함된다. 통제된 비교 실험(Controlled Comparison)에서는 관측된 차이가 주로 디코딩 구성에서 비롯된 것인지 판단할 수 있도록 동일하게 학습된 모델 매개변수(Trained Model Parameter)와 평가 데이터셋(Evaluation Dataset)을 사용해야 한다.

재현성(Reproducibility)은 또 다른 중요한 공학적 고려사항(Engineering Consideration)이다. 탐욕적 디코딩과 전통적인 빔 탐색은 일관된 수치 연산(Numerical Execution)과 동점 처리 규칙(Tie-Breaking Rule)이 적용되는 경우 일반적으로 결정론적(Deterministic)인 반면, 샘플링 방법은 확률적 변동성(Stochastic Variation)을 도입한다. 확률적 추론 전략(Probabilistic Inference Strategy)을 신뢰성 있게 비교하려면 난수 시드 관리(Random Seed Management), 디코딩 매개변수 문서화(Decoding Parameter Documentation) 및 여러 생성 실행(Generation Run)에 걸친 반복 평가(Repeated Evaluation)가 필요하다.

궁극적으로 탐욕적 디코딩(Greedy Decoding), 빔 탐색(Beam Search) 및 샘플링 방법(Sampling Method)은 Seq2Seq 모델이 학습한 조건부 확률 분포를 탐색하는 서로 다른 접근 방식을 나타낸다. 탐욕적 디코딩은 계산의 단순성(Computational Simplicity)을 우선시하고, 빔 탐색은 후보 탐색(Candidate Exploration)의 범위를 확장하며, 샘플링 방법은 확률적 다양성(Probabilistic Diversity)을 강조한다. 각각의 장점(Advantage), 한계(Limitation) 및 공학적 상충 관계(Engineering Trade-Off)에 대한 이해는 응용 분야별 요구사항(Application-Specific Requirement)을 충족하는 신뢰성 높은 시퀀스 생성 시스템(Sequence Generation System)을 설계하는 데 필수적이다.

## 04.05 Attention in Seq2Seq

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

어텐션 메커니즘(Attention Mechanism)은 시퀀스 투 시퀀스(Sequence-to-Sequence, Seq2Seq) 아키텍처의 근본적인 발전을 나타내며, 디코더(Decoder)가 출력 생성(Output Generation) 과정에서 입력 시퀀스(Input Sequence)의 관련 정보에 선택적으로 접근할 수 있도록 한다. 전체 입력을 고정 차원 문맥 벡터(Fixed-Dimensional Context Vector)로 압축하는 기존의 인코더-디코더 모델(Encoder-Decoder Model)과 달리, 어텐션 기반 모델(Attention-Based Model)은 각 디코딩 단계(Decoding Step)의 요구사항에 따라 동적 문맥 표현(Dynamic Contextual Representation)을 구성한다.

초기의 순환 기반 Seq2Seq 아키텍처(Recurrent Seq2Seq Architecture)는 입력 시퀀스를 요약하기 위해 인코더(Encoder)의 최종 은닉 상태(Final Hidden State)에 크게 의존한다. 장단기 기억(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU) 아키텍처는 정보 유지 능력(Information Retention)을 향상시키지만, 길고 복잡한 시퀀스를 단일 벡터(Single Vector)로 압축하면 표현 병목 현상(Representational Bottleneck)이 발생한다. 중요한 정보가 손실되거나 생성 과정에서 디코더가 해당 정보를 검색하기 어려워질 수 있다.

어텐션은 인코더 은닉 상태 시퀀스(Sequence of Encoder Hidden States)를 보존하고 이러한 표현에 디코더가 접근할 수 있도록 함으로써 이러한 한계를 해결한다. 디코더는 최종 인코더 상태(Final Encoder State)에만 의존하는 대신 각 디코딩 단계에서 서로 다른 입력 위치(Input Position)의 관련성(Relevance)을 평가한다. 이러한 메커니즘은 모델이 문맥 정보(Contextual Information)를 동적으로 검색할 수 있도록 하며, 복잡한 입출력 관계(Input-Output Relationship)를 처리하는 능력을 향상시킨다.

기본적인 어텐션 연산(Attention Computation)은 디코더 표현(Decoder Representation)과 사용 가능한 인코더 은닉 상태 사이의 정렬 점수(Alignment Score)를 계산하는 과정으로 구성된다. 이러한 점수는 현재 디코딩 연산에 대한 각각의 입력 위치의 상대적 관련성(Relative Relevance)을 나타낸다. 일반적으로 소프트맥스(Softmax)와 같은 정규화 함수(Normalization Function)는 정렬 점수를 유효한 입력 위치에 대한 확률 분포(Probability Distribution)를 형성하는 어텐션 가중치(Attention Weight)로 변환한다.

이후 문맥 벡터(Context Vector)는 인코더 은닉 상태의 가중합(Weighted Sum)으로 계산된다. 높은 어텐션 가중치와 연관된 인코더 표현(Encoder Representation)은 결과적인 문맥 벡터에 더욱 크게 기여한다. 어텐션 가중치는 연속적인 디코딩 단계마다 다시 계산되므로 문맥 벡터는 출력 생성 과정 전반에 걸쳐 동적으로 변화하며, 이를 통해 디코더는 입력 시퀀스의 서로 다른 부분을 강조할 수 있다.

즈미트리 바다나우(Dzmitry Bahdanau), 조경현(Kyunghyun Cho) 및 요슈아 벤지오(Yoshua Bengio)가 제안한 바다나우 어텐션(Bahdanau Attention)은 신경망 기계 번역(Neural Machine Translation, NMT)을 위해 개발된 초기의 영향력 있는 어텐션 메커니즘 중 하나이다. 이는 원본 및 목표 시퀀스 요소(Source and Target Sequence Elements) 사이의 소프트 정렬(Soft Alignment)을 학습함으로써 순환 기반 인코더-디코더 아키텍처를 확장한다. 이러한 접근 방식은 고정 차원 표현에만 의존하지 않으면서 디코더가 관련 원본 정보(Source Information)를 검색하는 능력을 크게 향상시킨다.

바다나우 어텐션은 정렬 점수 함수(Alignment Scoring Function)가 변환된 인코더 및 디코더 표현을 덧셈(Addition)을 통해 결합하기 때문에 일반적으로 가산 어텐션(Additive Attention)이라고 불린다. 결합된 표현(Combined Representation)은 일반적으로 쌍곡 탄젠트(Hyperbolic Tangent, Tanh)와 같은 비선형 활성화 함수(Nonlinear Activation Function)를 통해 처리된 후 스칼라 정렬 점수(Scalar Alignment Score)로 투영된다. 이러한 점수 계산 네트워크(Scoring Network)의 매개변수는 지도 학습(Supervised Learning) 과정에서 나머지 인코더-디코더 매개변수와 함께 공동으로 학습된다.

초기의 바다나우 아키텍처(Bahdanau Architecture)에서는 현재 디코더 상태(Current Decoder State)를 계산하기 전에 이전 디코더 은닉 상태(Previous Decoder Hidden State)를 사용하여 개별 인코더 표현의 관련성을 평가한다. 계산된 정렬 점수는 원본 위치(Source Position) 전반에 걸쳐 정규화되며, 현재 문맥 벡터를 결정하는 어텐션 가중치를 생성한다. 이러한 문맥 벡터는 디코더 상태 갱신(Decoder State Update)과 이후 다음 목표 요소(Next Target Element)의 예측에 기여한다.

바다나우 어텐션의 중요한 특성 중 하나는 학습 가능한 변환(Learned Transformation)을 통해 인코더와 디코더 표현을 비교할 수 있다는 것이다. 이러한 변환은 인코더와 디코더의 은닉 차원(Hidden Dimension)이 서로 다른 경우에도 어텐션 메커니즘이 동작할 수 있도록 한다. 비선형 점수 함수(Nonlinear Scoring Function)는 추가적인 표현 유연성(Representational Flexibility)을 제공하며, 모델이 원본 정보와 목표 생성 요구사항(Target Generation Requirement) 사이의 복잡한 관계를 학습할 수 있도록 한다.

기계 번역(Machine Translation) 과정에서 바다나우 어텐션은 디코더가 연속적인 목표 단어(Target Word)를 생성하면서 서로 다른 원본 단어(Source Word)를 강조할 수 있도록 한다. 언어마다 문법적 구조(Grammatical Structure)와 단어 순서(Word Order)가 서로 다른 경우가 많으므로 학습된 정렬(Learned Alignment)이 반드시 엄격한 순차적 패턴(Sequential Pattern)을 따르는 것은 아니다. 모델은 멀리 떨어진 원본 위치(Distant Source Position)에 어텐션을 할당할 수 있으며, 이를 통해 유연한 언어적 변환(Linguistic Transformation)과 문맥적 해석(Contextual Interpretation)을 지원한다.

민탕 루옹(Minh-Thang Luong), 히에우 팜(Hieu Pham) 및 크리스토퍼 매닝(Christopher D. Manning)이 제안한 루옹 어텐션(Luong Attention)은 순환 기반 신경망 기계 번역 아키텍처에 어텐션을 통합하기 위한 대안적인 프레임워크(Alternative Framework)를 제공한다. 이는 여러 정렬 점수 함수를 연구하고 전역 어텐션(Global Attention)과 지역 어텐션(Local Attention) 접근 방식을 모두 도입한다. 이러한 설계는 표현 유연성(Representational Flexibility), 계산 효율성(Computational Efficiency) 및 접근 가능한 원본 정보의 범위 사이에서 서로 다른 상충 관계(Trade-Off)를 제공한다.

초기의 바다나우 공식화(Bahdanau Formulation)와 달리, 전통적인 루옹 어텐션 아키텍처는 먼저 현재 디코더 은닉 상태(Current Decoder Hidden State)를 계산한 후 해당 상태를 사용하여 인코더 표현을 평가한다. 계산된 문맥 벡터는 현재 디코더 상태와 결합되어 어텐션 기반 은닉 표현(Attentional Hidden Representation)을 구성한다. 이후 이러한 표현은 목표 어휘 집합(Target Vocabulary)에 대한 출력 확률 분포(Output Probability Distribution)를 계산하는 데 사용된다.

루옹 어텐션은 내적(Dot-Product), 일반 점수 계산(General Scoring) 및 연결 기반 점수 계산(Concatenation-Based Scoring)을 포함하는 여러 대표적인 정렬 점수 함수를 지원한다. 내적 점수 계산(Dot-Product Scoring)은 인코더와 디코더 은닉 표현(Hidden Representation) 사이의 유사도(Similarity)를 직접 측정한다. 이러한 접근 방식은 계산적으로 단순하고 호환되는 표현 차원(Representation Dimension)을 요구하므로, 아키텍처가 이미 적절하게 정렬된 은닉 공간(Hidden Space)을 제공하는 경우 유용하다.

일반 점수 함수(General Scoring Function)는 인코더와 디코더 표현 사이의 곱셈 기반 상호작용(Multiplicative Interaction)을 계산하기 전에 학습 가능한 변환 행렬(Learned Transformation Matrix)을 도입한다. 이러한 변환은 직접적인 내적 점수 계산보다 높은 유연성을 제공하며 서로 다른 표현 차원을 수용할 수 있다. 학습된 행렬(Learned Matrix)은 어텐션 메커니즘이 목표 시퀀스 생성 작업(Target Sequence Generation Task)과 특히 관련성이 높은 관계를 강조할 수 있도록 한다.

연결 기반 점수 계산(Concatenation-Based Scoring)은 인코더와 디코더 표현을 결합하고 결과 벡터를 학습 가능한 비선형 변환(Learned Nonlinear Transformation)을 통해 처리한다. 이러한 공식화는 가산 어텐션(Additive Attention)과 밀접한 관련이 있으며, 단순한 내적 연산(Dot-Product Operation)보다 높은 점수 계산 유연성(Scoring Flexibility)을 제공한다. 그러나 추가적인 변환 매개변수(Transformation Parameter)와 비선형 연산(Nonlinear Computation)은 더욱 직접적인 곱셈 기반 점수 계산 방식과 비교하여 계산 요구사항(Computational Requirement)을 증가시킬 수 있다.

전역 어텐션(Global Attention)은 각 디코딩 단계에서 사용 가능한 모든 인코더 은닉 상태를 평가한다. 이러한 접근 방식은 디코더가 유효한 원본 위치(Valid Source Position)에 제한 없이 접근할 수 있도록 하며, 멀리 떨어진 시퀀스 요소 사이의 복잡한 관계를 지원한다. 그러나 정렬 연산(Alignment Computation)의 개수는 입력 및 출력 시퀀스 길이(Input and Output Sequence Length)가 증가함에 따라 함께 증가하므로 긴 시퀀스를 처리할 때 상당한 계산 비용(Computational Cost)과 메모리 비용(Memory Cost)이 발생할 수 있다.

지역 어텐션(Local Attention)은 입력 시퀀스의 선택된 영역(Selected Region)으로 어텐션 범위를 제한함으로써 이러한 계산 부담(Computational Burden)을 감소시킨다. 루옹 프레임워크(Luong Framework)에서 모델은 사전에 정의된 단조 정렬 위치(Monotonic Alignment Position)를 사용하거나 어텐션이 집중되는 적절한 원본 위치를 예측할 수 있다. 이러한 지역화된 접근 방식(Localized Approach)은 불필요한 연산을 감소시키지만, 선택된 어텐션 윈도우(Attention Window) 외부에 위치한 관련 정보를 놓칠 수 있다.

바다나우 어텐션(Bahdanau Attention)과 루옹 어텐션(Luong Attention)은 학습된 원본-목표 정렬(Learned Source-Target Alignment)을 통해 동적 문맥 벡터(Dynamic Context Vector)를 구성한다는 기본적인 목적을 공유한다. 두 접근 방식의 주요 차이점은 정렬 점수 함수, 디코더 상태 갱신에 대한 어텐션 연산 시점(Timing of Attention Computation) 및 원본 위치의 처리 방식에 있다. 각각의 접근 방식의 적합성은 모델 아키텍처(Model Architecture), 시퀀스 특성(Sequence Characteristic) 및 계산 요구사항에 따라 결정된다.

어텐션 매개변수(Attention Parameter)는 시퀀스 생성 목적 함수(Sequence Generation Objective)를 통해 인코더 및 디코더 매개변수와 공동으로 최적화된다. 역전파(Backpropagation) 과정에서 기울기(Gradient)는 문맥 벡터, 어텐션 가중치, 정렬 점수 및 인코더 표현을 통해 전파된다. 이는 디코더와 개별 인코더 상태 사이에 추가적인 계산 경로(Computational Pathway)를 형성하여 정보 검색(Information Retrieval)을 촉진하고 관련 원본 위치에 대한 기울기 전달(Gradient Access)을 개선한다.

어텐션 마스킹(Attention Masking)은 배치(Batch) 내에서 가변 길이 입력 시퀀스(Variable-Length Input Sequence)를 처리할 때 필수적이다. 패딩 위치(Padding Position)는 의미 있는 원본 정보를 포함하지 않으므로 어텐션 확률 분포(Attention Probability Distribution)에서 제외되어야 한다. 소프트맥스 정규화(Softmax Normalization) 이전에 적절한 마스크(Mask)를 적용하면 모델이 패딩된 위치에 어텐션 가중치를 할당하는 것을 방지하고 유효한 인코더 표현(Valid Encoder Representation)으로부터 문맥 벡터가 구성되도록 보장할 수 있다.

정렬 시각화(Alignment Visualization)는 Seq2Seq 모델이 학습한 어텐션 관계(Attention Relationship)를 분석하기 위한 실용적인 방법을 제공한다. 여러 디코딩 단계에 걸쳐 수집된 어텐션 가중치는 2차원 정렬 행렬(Two-Dimensional Alignment Matrix)로 구성될 수 있다. 한 차원은 원본 시퀀스 위치(Source Sequence Position)에 대응하며, 다른 차원은 목표 시퀀스 위치(Target Sequence Position)에 대응한다. 각각의 행렬 요소(Matrix Element)는 특정 디코딩 단계에서 특정 원본 위치에 할당된 어텐션 가중치를 나타낸다.

정렬 행렬(Alignment Matrix)은 일반적으로 더 높은 어텐션 가중치를 더욱 뚜렷한 색상 강도(Color Intensity)로 표현하는 히트맵(Heatmap) 형태로 표시된다. 기계 번역에서 이러한 시각화는 디코더가 대응하는 원본 단어를 강조하는지, 단조 관계(Monotonic Relationship)를 따르는지 또는 상당한 단어 재정렬(Word Reordering)을 수행하는지를 보여줄 수 있다. 이러한 관찰은 학습된 정렬 동작(Learned Alignment Behavior)과 시퀀스 변환 과정(Sequence Transformation Process)에 대한 정성적 평가(Qualitative Evaluation)를 지원할 수 있다.

정렬 시각화는 잠재적인 모델 실패 패턴(Model Failure Pattern)을 식별하는 데에도 유용하다. 지나치게 분산된 어텐션 분포(Diffuse Attention Distribution)는 관련 원본 정보를 식별하는 데 어려움이 있음을 나타낼 수 있으며, 동일한 원본 위치에 반복적으로 집중하는 현상은 반복적인 출력(Repetitive Output)과 함께 나타날 수 있다. 중요한 입력 영역에 대한 어텐션의 누락 또는 약화는 생성된 시퀀스가 관련 정보를 누락하거나 의미적 불일치(Semantic Inconsistency)를 나타낼 때 진단적 단서(Diagnostic Clue)를 제공할 수 있다.

그러나 어텐션 가중치를 모델 의사결정(Model Decision)에 대한 완전한 설명(Complete Explanation)으로 자동 해석해서는 안 된다. 최종 출력(Final Output)은 디코더 상태, 학습된 변환, 이전에 생성된 요소 및 기타 아키텍처 구성요소(Architectural Component)에도 의존한다. 높은 어텐션 가중치는 특정 문맥 연산(Context Computation)에 대한 높은 기여도(Contribution)를 나타내지만, 이에 대응하는 입력 요소가 최종 예측에 미치는 인과적 중요성(Causal Importance)을 반드시 입증하는 것은 아니다.

기계 번역을 넘어 어텐션 기반 Seq2Seq 아키텍처는 텍스트 요약(Text Summarization), 대화 생성(Dialogue Generation), 코드 생성(Code Generation), 시계열 예측(Time-Series Forecasting) 및 로봇 궤적 예측(Robotic Trajectory Prediction)을 지원한다. 어텐션은 디코더가 중요한 문서 구절(Document Passage), 관련 대화 정보(Conversational Information), 과거 센서 관측값(Historical Sensor Observation) 또는 중요한 시간적 사건(Temporal Event)을 강조하는 데 도움을 줄 수 있다. 학습된 정렬의 해석(Interpretation)과 유용성(Usefulness)은 각각의 응용 분야 특성에 따라 달라진다.

바다나우 어텐션과 루옹 어텐션의 개발은 어텐션 기반 신경망 아키텍처(Attention-Based Neural Architecture)의 전반적인 발전에 기여하였으며, 궁극적으로 트랜스포머(Transformer)의 개발에도 영향을 미쳤다. 트랜스포머 교차 어텐션(Transformer Cross-Attention)은 서로 다른 계산 공식화(Computational Formulation)를 사용하지만, 인코더 표현으로부터 관련 정보를 동적으로 검색한다는 기본 원리를 유지한다. 어텐션 점수 계산(Attention Scoring), 문맥 구성(Context Construction), 정렬 시각화(Alignment Visualization) 및 계산적 상충 관계(Computational Trade-Off)에 대한 이해는 고급 시퀀스 모델링(Advanced Sequence Modeling)과 현대 생성형 인공지능 시스템(Modern Generative AI System)을 학습하기 위한 필수적인 기반을 제공한다.

## 04.06 Seq2Seq Applications

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

시퀀스 투 시퀀스(Sequence-to-Sequence, Seq2Seq) 모델은 입력 시퀀스(Input Sequence)를 서로 다른 길이(Length), 구조(Structure) 및 의미적 특성(Semantic Characteristic)을 가진 출력 시퀀스(Output Sequence)로 변환하기 위한 유연한 프레임워크(Flexible Framework)를 제공한다. 인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 문맥적 이해(Contextual Understanding)와 조건부 시퀀스 생성(Conditional Sequence Generation)을 요구하는 다양한 응용 분야를 지원한다. 대표적인 응용 분야에는 기계 번역(Machine Translation), 텍스트 요약(Text Summarization), 대화 시스템(Dialogue System) 및 코드 생성(Code Generation)이 포함된다.

이러한 응용 분야는 운영 목적(Operational Objective)의 차이에도 불구하고 공통적인 계산 기반(Computational Foundation)을 공유한다. 인코더(Encoder)는 입력 시퀀스로부터 관련 정보를 추출하고, 디코더(Decoder)는 인코딩된 표현(Encoded Representation)을 조건으로 적절한 출력을 생성한다. 어텐션 메커니즘(Attention Mechanism)은 연속적인 출력 요소(Output Element)의 생성 과정 전반에 걸쳐 관련 입력 위치(Input Position)에 동적으로 접근할 수 있도록 함으로써 이러한 과정을 더욱 개선한다.

기계 번역(Machine Translation)은 Seq2Seq 모델링의 가장 초기이면서 영향력 있는 응용 분야 중 하나이다. 기계 번역의 목적은 원본 언어(Source Language)로 작성된 문장을 의미적으로 동등한 목표 언어(Target Language)의 문장으로 변환하는 것이다. 언어마다 어휘(Vocabulary), 문법적 구조(Grammatical Structure), 단어 순서(Word Order) 및 문맥적 표현(Contextual Expression)이 서로 다르므로 번역은 대응하는 단어나 개별 시퀀스 요소 사이의 직접적인 치환(Direct Substitution) 이상의 처리를 요구한다.

신경망 기계 번역(Neural Machine Translation, NMT)은 서로 다른 언어의 대응 문장을 포함하는 병렬 말뭉치(Parallel Corpus)로부터 번역 관계(Translation Relationship)를 직접 학습하기 위해 인코더-디코더 아키텍처를 활용한다. 인코더는 원본 문장(Source Sentence)의 문맥적 표현(Contextual Representation)을 구성하고, 디코더는 목표 언어 토큰(Target-Language Token)을 생성한다. 지도 학습(Supervised Learning)을 통해 모델은 수작업으로 구성된 문법 규칙(Grammatical Rule)이나 번역 사전(Translation Dictionary)에만 의존하지 않고 언어적 변환(Linguistic Transformation)을 학습한다.

어텐션 메커니즘은 원본 단어(Source Word)와 목표 단어(Target Word)가 반드시 동일한 순서 패턴(Ordering Pattern)을 따르는 것은 아니므로 기계 번역에서 특히 중요하다. 바다나우 어텐션(Bahdanau Attention)과 루옹 어텐션(Luong Attention)은 목표 토큰 생성(Target Token Generation) 과정에서 디코더가 관련 원본 위치(Source Position)를 강조할 수 있도록 한다. 이러한 학습된 정렬(Learned Alignment)은 문법적 재정렬(Grammatical Reordering), 문맥 기반 단어 선택(Contextual Word Selection) 및 서로 다른 언어적 구조 사이의 의미적 관계(Semantic Relationship) 보존을 지원한다.

번역 품질(Translation Quality)은 병렬 학습 데이터(Parallel Training Data)의 가용성(Availability)과 특성에 크게 의존한다. 규모가 크고 다양한 데이터셋(Dataset)은 일반적으로 어휘 포괄 범위(Vocabulary Coverage)와 문맥적 일반화(Contextual Generalization)를 향상시키며, 특화된 데이터셋(Specialized Dataset)은 도메인별 번역 요구사항(Domain-Specific Translation Requirement)을 지원한다. 그러나 부정확한 문장 정렬(Sentence Alignment), 일관되지 않은 전문 용어(Terminology) 및 불균형한 언어 표현(Imbalanced Language Representation)은 실제 응용 분야에서 번역 신뢰성(Translation Reliability)을 저하시키는 체계적 오류(Systematic Error)를 발생시킬 수 있다.

추론 전략(Inference Strategy) 역시 기계 번역 시스템의 품질에 영향을 미친다. 탐욕적 디코딩(Greedy Decoding)은 각 디코딩 단계(Decoding Step)에서 가장 높은 확률을 가진 토큰을 선택하여 효율적인 번역을 제공하는 반면, 빔 탐색(Beam Search)은 여러 후보 번역(Candidate Translation)을 탐색한다. 길이 정규화(Length Normalization)와 적절한 종료 기준(Termination Criterion)은 후보 선택(Candidate Selection)을 개선할 수 있지만, 높은 모델 확률(Model Probability)이 반드시 더 높은 의미적 정확성(Semantic Accuracy)이나 언어적 자연스러움(Linguistic Naturalness)을 보장하는 것은 아니다.

기계 번역 시스템은 일반적으로 BLEU, chrF 및 의미적 유사도(Semantic Similarity)와 번역 품질을 추정하는 학습 기반 평가 지표(Learned Evaluation Measure)를 사용하여 평가된다. 유창성(Fluency), 문맥적 적절성(Contextual Appropriateness), 전문 용어의 일관성(Terminology Consistency) 및 의미 보존(Preservation of Meaning)을 평가하기 위해서는 인간 평가(Human Evaluation)가 여전히 중요하다. 기술 번역(Technical Translation)과 법률 번역(Legal Translation)을 포함하는 특수 응용 분야에서는 미세한 번역 오류도 상당한 운영상의 결과(Operational Consequence)를 초래할 수 있으므로 추가적인 검증(Verification)이 필요하다.

텍스트 요약(Text Summarization)은 상대적으로 긴 입력 문서(Input Document)를 더 짧은 출력 시퀀스로 변환하는 Seq2Seq 모델링의 또 다른 주요 응용 분야이다. 텍스트 요약의 목적은 불필요한 세부 정보(Unnecessary Detail)와 중복성(Redundancy)을 감소시키면서 핵심 정보(Essential Information)를 보존하는 것이다. 요약 시스템(Summarization System)은 중요한 콘텐츠를 식별하고 서로 다른 문서 구역(Document Section) 사이의 관계를 이해하며, 의도된 정보 요구사항(Information Requirement)을 충족하는 일관된 표현(Coherent Representation)을 생성해야 한다.

텍스트 요약은 일반적으로 추출적 요약(Extractive Summarization)과 추상적 요약(Abstractive Summarization) 접근 방식으로 구분된다. 추출적 요약은 원본 문서(Source Document)에서 기존 문장이나 구절(Passage)을 선택하는 반면, 추상적 요약은 내재된 의미(Underlying Meaning)를 전달하는 새로운 텍스트 표현(Textual Expression)을 생성한다. Seq2Seq 아키텍처는 원본 문구(Original Wording)와 상당히 다른 출력 시퀀스를 생성할 수 있으므로 추상적 요약에 특히 적합하다.

추상적 요약 모델(Abstractive Summarization Model)에서 인코더는 원본 문서를 처리하고 문서의 의미적 특성(Semantic Characteristic)과 구조적 특성(Structural Characteristic)에 대한 표현을 구성한다. 디코더는 이러한 표현을 조건으로 압축된 시퀀스(Condensed Sequence)를 생성한다. 어텐션 메커니즘은 디코더가 서로 다른 원본 위치로부터 중요한 정보를 검색할 수 있도록 하며, 분산된 사실(Distributed Fact)과 개념(Concept)을 통합된 요약문(Unified Summary)으로 결합하는 과정을 지원한다.

장문 문서 요약(Long-Document Summarization)은 상당한 계산적 문제(Computational Challenge)와 표현적 문제(Representational Challenge)를 발생시킨다. 전통적인 순환 인코더(Recurrent Encoder)는 긴 문서 전반에 분산된 정보를 보존하는 데 어려움을 겪을 수 있으며, 어텐션 메커니즘은 높은 계산 비용(Computational Cost)을 요구할 수 있다. 계층적 인코딩(Hierarchical Encoding), 문서 분할(Document Segmentation) 및 장문 문맥 아키텍처(Long-Context Architecture)는 요약 과정에서 정보 포괄 범위(Information Coverage)를 향상시키고 계산 자원(Computational Resource)을 관리하기 위한 대안적인 접근 방식을 제공한다.

사실적 일관성(Factual Consistency)은 추상적 요약의 핵심 요구사항(Critical Requirement)이다. 생성된 요약문(Generated Summary)은 유창하고 일관되게 보이면서도 근거 없는 진술(Unsupported Statement), 잘못된 수치값(Incorrect Numerical Value) 또는 개체 사이의 왜곡된 관계(Distorted Relationship)를 포함할 수 있다. 이러한 오류는 디코더가 모든 진술을 원본 문서와 명시적으로 대조하여 검증하는 대신 확률적으로 텍스트를 생성하기 때문에 발생한다. 추가적인 근거 연결(Grounding) 및 검증 메커니즘(Verification Mechanism)은 신뢰성(Reliability)을 향상시키는 데 도움이 될 수 있다.

요약 성능(Summarization Performance)은 일반적으로 ROUGE, 의미적 유사도 측정(Semantic Similarity Measure) 및 정보성(Informativeness), 정합성(Coherence), 간결성(Conciseness), 사실적 정확성(Factual Accuracy)에 대한 인간 평가를 사용하여 평가된다. 어휘 중복 기반 평가 지표(Lexical Overlap Metric)는 유용한 정량적 비교(Quantitative Comparison)를 제공하지만, 요약문이 의도된 의미를 보존하는지 완전하게 판단할 수는 없다. 따라서 의료(Medical), 과학(Scientific), 금융(Financial) 및 산업(Industrial) 문서 요약에서는 응용 분야별 평가(Application-Specific Evaluation)가 필수적이다.

대화 시스템(Dialogue System)은 사용자 메시지(User Message)와 대화 이력(Conversational History)을 문맥적으로 적절한 응답(Contextually Appropriate Response)으로 변환하기 위해 Seq2Seq 아키텍처를 활용한다. 원본 시퀀스와 목표 시퀀스가 유사한 의미를 표현해야 하는 기계 번역과 달리, 대화 생성(Dialogue Generation)은 새로운 정보를 생성하거나 질문에 답변하거나 대화를 이어가는 것을 요구하는 경우가 많다. 동일한 입력에 대해서도 상당히 다른 여러 응답이 유효한 결과(Valid Output)가 될 수 있다.

대화 시스템의 인코더는 개별 사용자 메시지 또는 확장된 대화 이력(Extended Conversational History)을 처리할 수 있다. 인코더의 표현은 관련 언어 정보(Linguistic Information), 대화 문맥(Conversational Context) 및 잠재적으로 사용자가 의도한 목적(User\'s Intended Objective)을 포착한다. 이후 디코더는 이러한 표현을 조건으로 응답(Response)을 생성한다. 효과적인 대화 생성은 문법적으로 일관되고 유익한 출력(Informative Output)을 생성하면서 문맥적 관련성(Contextual Relevance)을 유지하는 것을 요구한다.

전통적인 Seq2Seq 대화 모델(Seq2Seq Dialogue Model)은 다양한 대화 문맥에서 일반적인 표현(Common Expression)에 높은 확률이 할당되기 때문에 획일적인 응답(Generic Response)을 생성하는 경우가 많다. 이러한 응답은 문법적으로 정확할 수 있지만 제한적인 정보 가치(Informational Value)만을 제공할 수 있다. 다양성 촉진 목적 함수(Diversity-Promoting Objective), 개선된 문맥적 표현(Improved Contextual Representation) 및 대안적인 디코딩 전략(Alternative Decoding Strategy)은 이러한 경향을 감소시킬 수 있다. 그러나 다양성의 증가만으로 더욱 유용하거나 정확한 응답이 보장되는 것은 아니다.

샘플링 방법(Sampling Method)은 여러 응답 시퀀스(Response Sequence)가 동일한 대화 목적(Conversational Objective)을 충족할 수 있으므로 대화 생성에서 특히 중요하다. 온도 조정(Temperature Scaling), 상위 K개 샘플링(Top-k Sampling) 및 상위 P 샘플링(Top-p Sampling)은 응답 다양성(Response Diversity)과 예측 가능성(Predictability)을 제어하기 위한 메커니즘을 제공한다. 이러한 기법의 구성(Configuration)은 대화 유연성(Conversational Flexibility)과 관련성이 부족하거나 일관되지 않거나 반복적이거나 사실적 근거가 없는 정보를 생성할 위험 사이에서 균형을 유지해야 한다.

다중 턴 대화(Multi-Turn Dialogue)는 대화 기억(Conversational Memory), 참조 해결(Reference Resolution) 및 연속적인 상호작용(Successive Interaction) 사이의 일관성과 관련된 추가적인 문제를 발생시킨다. 모델은 관련 없는 메시지에 불필요하게 의존하지 않으면서 관련 이력 정보(Historical Information)를 식별해야 한다. 계층적 인코더(Hierarchical Encoder), 어텐션 메커니즘 및 외부 메모리(External Memory) 또는 검색 구성요소(Retrieval Component)는 확장된 대화 문맥과 변화하는 사용자 요구사항(User Requirement)을 처리하는 능력을 향상시킬 수 있다.

대화 시스템 평가(Dialogue System Evaluation)는 문맥적 관련성(Contextual Relevance), 사실적 정확성(Factual Correctness), 응답 유용성(Response Usefulness), 대화 일관성(Conversational Consistency) 및 안전성(Safety)을 고려해야 한다. 서로 다른 응답이 동일하게 적절할 수 있으므로 전통적인 어휘 중복 기반 평가 지표만으로는 충분하지 않은 경우가 많다. 인간 평가(Human Evaluation), 작업 완료 측정(Task Completion Measurement) 및 시나리오 기반 테스트(Scenario-Based Testing)는 대화형 시퀀스 생성 시스템(Conversational Sequence Generation System)의 실질적인 효과를 판단하기 위한 상호 보완적인 근거(Complementary Evidence)를 제공한다.

코드 생성(Code Generation)은 Seq2Seq 모델링을 자연어 요구사항(Natural Language Requirement), 기존 소스 코드(Existing Source Code) 및 구조화된 프로그래밍 표현(Structured Programming Representation)의 변환 영역으로 확장한다. 모델은 기능적 설명(Functional Description)을 입력받아 이에 대응하는 프로그램 명령(Program Instruction)을 생성하거나, 서로 다른 프로그래밍 언어(Programming Language) 사이에서 코드를 변환하거나, 기존 구현(Existing Implementation)을 수정된 버전(Revised Version)으로 변환할 수 있다. 이러한 응용 분야는 의미적 이해(Semantic Understanding)와 형식적 프로그래밍 제약조건(Formal Programming Constraint)의 준수를 모두 요구한다.

자연어 기반 코드 생성(Natural Language-to-Code Generation)에서 인코더는 요청된 기능(Requested Functionality), 입력 조건(Input Condition), 예상 출력(Expected Output) 및 기타 관련 요구사항에 대한 표현을 구성한다. 디코더는 명시된 동작(Specified Behavior)을 구현하기 위한 프로그래밍 토큰(Programming Token)의 시퀀스를 생성한다. 일반적인 텍스트 생성(Text Generation)과 달리 코드 생성은 구문(Syntax), 변수 관계(Variable Relationship), 제어 흐름(Control Flow) 및 실행 가능한 프로그램 의미론(Executable Program Semantics)에 대한 엄격한 고려를 요구한다.

코드 투 코드 변환(Code-to-Code Transformation)에는 프로그래밍 언어 변환(Programming Language Translation), 자동 버그 수정(Automated Bug Repair), 코드 완성(Code Completion) 및 소프트웨어 리팩터링(Software Refactoring)이 포함된다. Seq2Seq 아키텍처는 원본 코드(Original Code)와 수정된 코드(Modified Code)의 쌍으로 구성된 학습 예제(Paired Training Example)로부터 이러한 변환을 학습할 수 있다. 추상 구문 트리(Abstract Syntax Tree, AST), 타입 시스템(Type System) 또는 의존성 관계(Dependency Relationship)의 구조적 정보(Structural Information)를 통합하면 변환 과정에서 프로그램 동작(Program Behavior)을 보존하는 모델의 능력을 더욱 향상시킬 수 있다.

생성된 코드의 품질(Code Quality)은 참조 구현(Reference Implementation)과의 토큰 수준 유사도(Token-Level Similarity)만으로 판단할 수 없다. 여러 프로그램은 서로 다른 알고리즘(Algorithm)과 구조적 구성(Structural Arrangement)을 사용하여 동일한 기능을 구현할 수 있다. 반대로 참조 구현과 매우 유사한 프로그램도 미세한 논리적 오류(Logical Error)를 포함할 수 있다. 따라서 실행 기반 평가(Execution-Based Evaluation), 단위 테스트(Unit Testing), 정적 분석(Static Analysis) 및 보안 검증(Security Verification)은 코드 생성 평가(Code Generation Assessment)의 필수적인 구성요소이다.

기계 번역(Machine Translation), 텍스트 요약(Text Summarization), 대화 시스템(Dialogue System) 및 코드 생성(Code Generation) 전반에서 성공적인 Seq2Seq 응용은 데이터 준비(Data Preparation), 인코더-디코더 표현(Encoder-Decoder Representation), 어텐션 메커니즘(Attention Mechanism), 학습 목적 함수(Training Objective), 추론 전략(Inference Strategy) 및 평가 절차(Evaluation Procedure)의 유기적인 설계에 의존한다. 현대의 트랜스포머 아키텍처(Transformer Architecture)가 많은 응용 분야에서 전통적인 순환 기반 구현(Recurrent Implementation)을 상당 부분 대체하였지만, Seq2Seq의 기본 원리는 여전히 조건부 생성(Conditional Generation)의 핵심이며 고급 언어 모델링(Advanced Language Modeling)과 생성형 인공지능 시스템(Generative AI System)을 위한 필수적인 기반을 제공한다.

## 04.07 Limitations and Evolution

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

시퀀스 투 시퀀스(Sequence-to-Sequence, Seq2Seq) 모델은 가변 길이 입력 시퀀스(Variable-Length Input Sequence)를 이에 대응하는 출력 시퀀스(Output Sequence)로 변환하기 위한 중요한 기반을 확립하였다. 기계 번역(Machine Translation), 텍스트 요약(Text Summarization), 대화 시스템(Dialogue System) 및 코드 생성(Code Generation)에서의 성공에도 불구하고, 전통적인 Seq2Seq 아키텍처는 여러 구조적 한계(Structural Limitation)와 계산적 한계(Computational Limitation)를 나타낸다. 이러한 한계는 더욱 유연하고 확장 가능한 시퀀스 모델링 아키텍처(Sequence Modeling Architecture)의 개발을 촉진하였다.

초기 Seq2Seq 모델의 근본적인 한계 중 하나는 고정 차원 문맥 벡터 병목 현상(Fixed-Dimensional Context Vector Bottleneck)이다. 전통적인 순환 기반 인코더-디코더 아키텍처(Recurrent Encoder-Decoder Architecture)에서 인코더(Encoder)는 전체 입력 시퀀스를 단일 표현(Single Representation)으로 압축한다. 입력의 길이(Length)나 복잡성(Complexity)과 관계없이 디코더(Decoder)는 이러한 표현으로부터 모든 관련 정보를 검색해야 하므로 인코딩(Encoding) 과정에서 상당한 정보 손실(Information Loss)이 발생할 수 있다.

이러한 표현 병목 현상(Representational Bottleneck)은 여러 의미적 관계(Semantic Relationship) 또는 분산된 문맥 정보(Distributed Contextual Information)를 포함하는 긴 시퀀스를 처리할 때 더욱 심각한 문제가 된다. 장단기 기억(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU) 아키텍처는 정보 유지 능력(Information Retention)을 향상시키지만, 은닉 상태(Hidden State)는 제한된 표현 용량(Representational Capacity)을 가진다. 결과적으로 이전 입력 위치의 중요한 세부 정보를 디코딩(Decoding) 과정에서 복원하기 어려워질 수 있다.

또 다른 주요 한계는 장거리 의존성(Long-Range Dependency)의 학습과 관련된다. 순환 아키텍처(Recurrent Architecture)는 연속적인 은닉 상태 전이(Hidden State Transition)를 통해 정보를 전파하며, 멀리 떨어진 시퀀스 요소 사이에 긴 계산 경로(Computational Path)를 형성한다. 학습 과정에서 기울기(Gradient)는 시간 역전파(Backpropagation Through Time, BPTT)를 사용하여 이러한 경로를 따라 전파되어야 하므로 기울기 소실(Vanishing Gradient)이나 기울기 폭발(Exploding Gradient)이 발생할 수 있으며, 멀리 떨어진 요소 사이의 관계를 비효율적으로 학습하게 될 수 있다.

LSTM과 GRU 아키텍처는 정보 유지와 상태 갱신(State Update)을 조절하는 게이팅 메커니즘(Gating Mechanism)을 통해 이러한 어려움을 부분적으로 해결한다. 그럼에도 불구하고 이러한 메커니즘은 장거리 의존성 학습(Long-Range Dependency Learning)과 관련된 문제를 완전히 제거하지는 못한다. 시퀀스 길이(Sequence Length)와 문맥적 복잡성(Contextual Complexity)이 증가함에 따라 순환 모델(Recurrent Model)은 관련 정보를 유지하고 중요한 관측값(Important Observation)과 관련 없는 이력 정보(Irrelevant Historical Information)를 구분하는 데 여전히 어려움을 겪을 수 있다.

순차적 연산(Sequential Computation)은 또 다른 중요한 아키텍처적 한계(Architectural Limitation)를 나타낸다. 순환 인코더(Recurrent Encoder)와 순환 디코더(Recurrent Decoder)에서 각 시간 단계(Time Step)의 은닉 상태는 이전 은닉 상태에 의존한다. 이러한 의존성(Dependency)은 시퀀스 위치 전반에 걸친 병렬 처리(Parallel Processing)를 제한하고 순환 아키텍처가 현대적인 GPU 가속기(GPU Accelerator)를 충분히 활용하지 못하게 한다. 특히 긴 시퀀스를 포함하는 대규모 데이터셋(Extensive Dataset)으로 대형 모델(Large Model)을 학습할 때 이러한 문제가 두드러진다.

전통적인 Seq2Seq 디코딩의 자기회귀적 특성(Autoregressive Nature)은 추론 지연 시간(Inference Latency)도 발생시킨다. 일반적으로 다음 출력 요소를 예측하기 전에 현재 출력 요소(Output Element)가 먼저 생성되어야 한다. 결과적으로 전체 생성 시간(Total Generation Time)은 출력 시퀀스 길이가 증가함에 따라 함께 증가한다. 이러한 한계는 신속하고 예측 가능한 응답(Predictable Response)을 요구하는 실시간 번역(Real-Time Translation), 대화형 시스템(Interactive Dialogue System) 및 로봇 응용 분야(Robotic Application)에서 특히 중요하다.

교사 강요(Teacher Forcing)는 학습 조건(Training Condition)과 추론 조건(Inference Condition) 사이에 추가적인 불일치(Discrepancy)를 발생시킨다. 학습 과정에서 디코더는 올바른 이전 목표 요소(Previous Target Element)를 제공받지만, 추론 과정에서는 자신의 예측값에 의존해야 한다. 노출 편향(Exposure Bias)이라고 알려진 이러한 불일치는 모델의 예측이 지도 학습(Supervised Learning) 과정에서 관측된 패턴으로부터 벗어날 때 디코더가 익숙하지 않은 이력 문맥(Unfamiliar Historical Context)에 직면하게 만들 수 있다.

예측 오류(Prediction Error)는 자기회귀 생성(Autoregressive Generation) 과정 전반에 걸쳐 누적될 수 있으며, 특히 초기의 잘못된 예측이 후속 디코딩 결정(Subsequent Decoding Decision)에 영향을 미칠 때 이러한 현상이 심화된다. 이러한 오류 전파(Error Propagation)는 반복적인 출력(Repetitive Output), 의미적 불일치(Semantic Inconsistency), 불완전한 번역(Incomplete Translation) 또는 잘못된 시퀀스 종료(Incorrect Sequence Termination)를 발생시킬 수 있다. 스케줄 샘플링(Scheduled Sampling)과 시퀀스 수준 최적화(Sequence-Level Optimization)는 이러한 문제를 해결하고자 하지만, 그 효과는 작업의 특성과 학습 구성(Training Configuration)에 따라 달라진다.

추론 전략(Inference Strategy)은 전역적으로 최적인 출력 시퀀스(Globally Optimal Output Sequence)를 식별하는 것이 일반적으로 계산 측면에서 실용적이지 않기 때문에 추가적인 한계를 발생시킨다. 탐욕적 디코딩(Greedy Decoding)은 효율성을 우선시하지만 이전 선택을 재검토할 수 없으며, 빔 탐색(Beam Search)은 추가적인 계산 비용(Computational Cost)을 사용하여 여러 후보 시퀀스(Candidate Sequence)를 탐색한다. 두 전략 모두 생성된 출력이 목표 응용 분야의 의미적 요구사항(Semantic Requirement)이나 기능적 요구사항(Functional Requirement)을 충족한다는 것을 보장하지는 않는다.

어텐션 메커니즘(Attention Mechanism)의 개발은 고정 차원 문맥 벡터 병목 현상을 극복하기 위한 주요 발전 단계(Evolutionary Step)를 나타낸다. 어텐션은 전체 입력을 단일 표현으로 압축하는 대신 디코더가 개별 인코더 은닉 상태(Individual Encoder Hidden State)에 동적으로 접근할 수 있도록 한다. 이러한 접근 방식은 문맥 정보 검색(Contextual Information Retrieval)을 개선하고 입력 및 출력 시퀀스 요소 사이에 더욱 직접적인 계산 경로(Direct Computational Pathway)를 제공한다.

바다나우 어텐션(Bahdanau Attention)은 목표 시퀀스 생성(Target Sequence Generation) 과정에서 디코더가 관련 원본 위치(Source Position)를 식별할 수 있도록 하는 학습 기반 가산 정렬 메커니즘(Learned Additive Alignment Mechanism)을 도입하였다. 이후 루옹 어텐션(Luong Attention)은 대안적인 정렬 점수 함수(Alignment Scoring Function)와 전역 어텐션(Global Attention) 및 지역 어텐션(Local Attention) 구성을 연구하였다. 이러한 발전은 특히 기계 번역 분야에서 순환 기반 Seq2Seq 아키텍처의 표현 능력(Representational Capability)을 크게 확장하였다.

이러한 개선에도 불구하고 전통적인 어텐션 기반 Seq2Seq 모델(Attention-Based Seq2Seq Model)은 순환 구성요소(Recurrent Component)의 순차적 의존성(Sequential Dependency)을 유지한다. 또한 전역 어텐션은 원본 위치와 목표 위치 사이의 정렬 연산(Alignment Computation)을 요구하므로 시퀀스 길이가 증가함에 따라 계산 요구사항(Computational Requirement)도 증가한다. 지역 어텐션은 접근 가능한 원본 영역(Accessible Source Region)을 제한하여 이러한 부담을 감소시키지만, 선택된 어텐션 윈도우(Attention Window) 외부에 위치한 중요한 정보를 놓칠 수 있다.

2017년 트랜스포머 아키텍처(Transformer Architecture)의 등장은 시퀀스 모델링(Sequence Modeling)의 발전 과정에서 근본적인 전환점(Fundamental Transition)을 나타낸다. 트랜스포머는 순환 상태 전이(Recurrent State Transition)를 어텐션 기반 연산(Attention-Based Computation)과 순방향 신경망(Feedforward Neural Network)으로 대체하였다. 학습 과정에서 시퀀스 위치를 병렬로 처리함으로써 트랜스포머 아키텍처는 계산 효율성(Computational Efficiency)을 크게 향상시키고 훨씬 더 큰 규모의 시퀀스 생성 모델(Sequence Generation Model)을 개발할 수 있도록 하였다.

자기 어텐션(Self-Attention)은 각각의 시퀀스 위치가 동일한 시퀀스 내에서 접근이 허용된 다른 위치와 직접적으로 상호작용할 수 있도록 한다. 순환 아키텍처와 달리 정보는 모든 중간 은닉 상태(Intermediate Hidden State)를 거쳐 전파될 필요가 없다. 이러한 메커니즘은 멀리 떨어진 요소 사이에 더욱 짧은 계산 경로(Shorter Computational Path)를 형성하고, 모델이 복잡한 문맥적 관계(Contextual Relationship)와 장거리 의존성을 포착하는 능력을 향상시킨다.

다중 헤드 어텐션(Multi-Head Attention)은 여러 어텐션 연산이 서로 다른 학습된 표현 공간(Learned Representation Space)을 동시에 분석할 수 있도록 함으로써 이러한 능력을 더욱 확장한다. 개별 어텐션 헤드(Attention Head)는 서로 다른 문맥적 관계, 위치 패턴(Positional Pattern) 또는 의미적 특성(Semantic Characteristic)을 강조할 수 있다. 이러한 표현을 결합한 결과는 단일 어텐션 연산(Single Attention Operation)보다 높은 유연성을 제공하지만, 개별 헤드가 반드시 서로 구별되거나 해석 가능한 기능(Interpretable Function)을 학습하는 것은 아니다.

트랜스포머 아키텍처는 순환 상태 전이를 통해 시퀀스 순서(Sequential Order)를 본질적으로 인코딩하지 않으므로 추가적인 메커니즘을 통해 위치 정보(Positional Information)를 도입해야 한다. 위치 인코딩(Positional Encoding), 학습 가능한 위치 임베딩(Learned Positional Embedding), 상대적 위치 표현(Relative Position Representation) 및 회전 위치 임베딩(Rotary Position Embedding, RoPE)은 어텐션 기반 연산 내에서 시퀀스 순서와 위치 관계(Positional Relationship)를 표현하기 위한 서로 다른 접근 방식을 제공한다.

트랜스포머 기반 인코더-디코더 아키텍처(Transformer-Based Encoder-Decoder Architecture)는 순환 구성요소를 어텐션 기반 계층(Attention-Based Layer)으로 대체하면서 Seq2Seq의 기본 원리(Fundamental Principle)를 유지한다. T5와 BART와 같은 모델은 대규모 사전 학습(Large-Scale Pretraining)과 작업별 미세 조정(Task-Specific Fine-Tuning)이 통합된 아키텍처 프레임워크(Unified Architectural Framework) 내에서 번역, 요약, 질의응답(Question Answering) 및 기타 조건부 생성 작업(Conditional Generation Task)을 어떻게 지원할 수 있는지를 보여준다.

Seq2Seq 모델링의 발전은 디코더 전용 언어 모델(Decoder-Only Language Model)의 개발에도 기여하였다. 이러한 아키텍처는 입력 지시사항(Input Instruction), 문맥 정보 및 생성된 출력(Generated Output)을 통합된 자기회귀 시퀀스(Unified Autoregressive Sequence) 내에서 표현한다. 별도의 인코더(Separate Encoder)를 사용하지는 않지만, 조건부 시퀀스 생성(Conditional Sequence Generation)이라는 보다 광범위한 원리를 유지하며 전통적으로 인코더-디코더 아키텍처를 통해 해결하였던 다양한 작업을 지원한다.

대규모 사전 학습(Large-Scale Pretraining)은 시퀀스 생성 시스템(Sequence Generation System)의 개발 방식을 더욱 크게 변화시켰다. 전통적인 Seq2Seq 모델은 작업별 쌍 데이터셋(Task-Specific Paired Dataset)을 사용하여 학습되는 경우가 많았지만, 현대적인 사전 학습 아키텍처(Pretrained Architecture)는 방대한 데이터 집합(Extensive Data Collection)으로부터 일반적인 언어적 표현(Linguistic Representation)과 문맥적 표현(Contextual Representation)을 획득한다. 이후 미세 조정(Fine-Tuning), 지시사항 조정(Instruction Tuning) 및 문맥 내 학습(In-Context Learning)을 통해 이러한 표현이 다양한 후속 응용 분야(Downstream Application)를 지원할 수 있도록 한다.

그럼에도 불구하고 현대적인 어텐션 기반 아키텍처는 자체적인 계산적 한계(Computational Limitation)를 발생시킨다. 표준 밀집 자기 어텐션(Standard Dense Self-Attention)은 시퀀스 위치 사이의 상호작용을 요구하므로 시퀀스 길이에 대해 제곱 수준의 계산 복잡도(Quadratic Computational Complexity)를 가진다. 또한 자기회귀 추론(Autoregressive Inference) 과정에서 캐시된 어텐션 키와 값(Cached Attention Keys and Values)을 저장하는 데 필요한 메모리도 문맥 길이(Context Length)에 따라 증가하므로 장문 문맥 생성(Long-Context Generation)과 자원 제약 환경 배포(Resource-Constrained Deployment)에서 어려움을 발생시킨다.

효율적 어텐션 메커니즘(Efficient Attention Mechanism), 희소 어텐션(Sparse Attention), 선형 어텐션(Linear Attention) 및 상태 공간 모델(State Space Model, SSM)은 이러한 확장성 한계(Scalability Limitation)를 해결하기 위한 대안적인 접근 방식으로 등장하였다. 하이브리드 아키텍처(Hybrid Architecture)는 문맥 모델링 능력(Contextual Modeling Capability)과 계산 효율성 사이의 균형을 유지하기 위해 순환 기반(Recurrent), 합성곱 기반(Convolutional), 상태 공간 기반(State-Space) 및 어텐션 기반(Attention-Based) 구성요소를 결합한다. 이러한 발전은 아키텍처의 진화(Architectural Evolution)가 반드시 이전 시퀀스 모델링 원리의 완전한 폐기를 요구하는 것은 아니라는 점을 보여준다.

공학적 관점(Engineering Perspective)에서 아키텍처 선택(Architecture Selection)은 시퀀스 길이, 생성 품질(Generation Quality), 추론 지연 시간(Inference Latency), 메모리 사용량(Memory Consumption), 전력 효율성(Power Efficiency) 및 배포 요구사항(Deployment Requirement)을 고려해야 한다. 소형 순환 기반 Seq2Seq 모델(Compact Recurrent Seq2Seq Model)은 특정 임베디드 응용 분야(Embedded Application)와 스트리밍 응용 분야(Streaming Application)에서 여전히 유리할 수 있는 반면, 트랜스포머 기반 아키텍처는 일반적으로 대규모 문맥 모델링(Large-Scale Contextual Modeling)과 유연한 생성 작업(Flexible Generative Task)에 더욱 적합하다.

Seq2Seq 모델의 발전(Evolution of Seq2Seq Models)은 표현 병목 현상(Representational Bottleneck), 장거리 의존성 한계(Long-Range Dependency Limitation), 순차적 연산 제약(Sequential Computation Constraint) 및 제한적인 일반화 능력(Restricted Generalization Capability)을 점진적으로 해결해 왔다. 그러나 사실적 일관성(Factual Consistency), 오류 누적(Error Accumulation), 계산 확장성(Computational Scalability) 및 신뢰성 높은 생성(Reliable Generation)과 관련된 문제는 여전히 완전히 해결되지 않은 상태이다. 이러한 한계와 아키텍처적 전환(Architectural Transition)에 대한 이해는 고급 시퀀스 모델링(Advanced Sequence Modeling), 시계열 예측(Time-Series Forecasting) 및 현대 생성형 인공지능 시스템(Modern Generative Artificial Intelligence System)을 학습하기 위한 필수적인 기반을 제공한다.
