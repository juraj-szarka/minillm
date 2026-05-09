"""
WORD-LEVEL Simple LLM from Scratch (No APIs, No ML Libraries)
Much better results by using word tokens instead of characters
"""

import random
import math
import re
import time
from collections import defaultdict

# ======================
# CONFIGURATION
# ======================
EMBEDDING_SIZE = 50      # Size of word embeddings
HIDDEN_SIZE = 200       # Size of hidden layer
LEARNING_RATE = 0.01    # Learning rate for SGD
BATCH_SIZE = 16         # Mini-batch size
EPOCHS = 10000          # Training iterations
CONTEXT_LENGTH = 5      # Number of previous words to consider
GEN_TEMPERATURE = 0.3  # Lower temperature for more deterministic output

# ======================
# TRAINING DATA - Word-level, much more conversational
# ======================
TRAINING_TEXT = """
The Future of Intelligent Systems

In recent years technology has transformed modern systems in ways that are difficult to predict. Researchers across many countries continue to study how intelligent systems affect education, communication, economics, and culture. Some experts believe that artificial intelligence will become one of the most important inventions in human history, while others argue that society still underestimates the risks connected to automation and centralized control.

Artificial intelligence is already present in everyday life. Recommendation systems select videos, articles, and music. Navigation software optimizes transportation routes. Industrial robots assemble products with precision that would have been difficult to achieve decades ago. Large language models can summarize documents, answer questions, and generate software code. Although many of these systems appear impressive, they still rely heavily on statistical patterns rather than genuine understanding.

The development of computing infrastructure accelerated this transformation. Modern data centers contain enormous numbers of processors connected through high-speed networks. These facilities consume massive amounts of electrical energy and require sophisticated cooling systems. Engineers constantly search for methods to improve efficiency because energy costs represent a major operational expense.

Throughout history technological revolutions created both opportunities and instability. The industrial revolution increased productivity but also changed labor markets dramatically. Mechanization replaced some forms of manual labor while simultaneously creating entirely new industries. The same pattern may emerge with advanced automation and artificial intelligence.

Education systems face increasing pressure to adapt. Traditional memorization-based teaching methods may become less useful when information can be accessed instantly through digital systems. Instead, many educators emphasize critical thinking, creativity, communication, and interdisciplinary problem solving. Students who can adapt rapidly to changing technologies may have significant advantages in future economies.

Speech at a Technology Conference

Ladies and gentlemen,

We cannot ignore the pace of technological change. Every year new systems appear that reshape industries, communication, and even culture itself. However, innovation without responsibility creates instability. A society becomes stronger when knowledge is widely distributed and when technological progress benefits ordinary people rather than a small number of organizations.

The future will reward curiosity and discipline. Students who learn mathematics, engineering, communication, and programming will gain powerful tools for understanding the world. Yet technical skill alone is not enough. Ethics, philosophy, and social responsibility remain essential because technology influences human lives on enormous scales.

Every generation inherits unfinished problems. Climate change, energy infrastructure, urban congestion, and information reliability require long-term thinking. Artificial intelligence may help solve some of these challenges, but human cooperation remains necessary. Machines can optimize systems, analyze data, and automate processes, but humans still define goals and values.

Thank you.

The Structure of Modern Cities

Modern cities represent extremely complex systems composed of transportation networks, communication infrastructure, energy distribution systems, water management facilities, and millions of individual human decisions. Urban planners attempt to balance economic growth, housing availability, environmental sustainability, and transportation efficiency.

Some cities prioritize public transportation by building extensive metro systems and railway infrastructure. Others rely heavily on private vehicles, resulting in large highway networks and suburban expansion. Each approach creates different economic and environmental consequences.

High-density cities often achieve greater transportation efficiency because shorter distances reduce travel times and infrastructure requirements. However, high density can also increase housing costs and place pressure on public services. Urban planners therefore experiment with mixed-use zoning, green spaces, and advanced traffic management systems.

The rise of remote work may significantly influence urban development during the coming decades. If fewer people commute daily, office demand may decrease while residential preferences shift toward smaller cities or suburban regions. This transition could redistribute economic activity across wider geographic areas.

Conversation Between Two Engineers

“Elena, do you think autonomous systems will replace most industrial workers?”

“Not entirely,” Elena replied. “Automation works well for repetitive processes, but many tasks still require adaptability and physical reasoning.”

David looked at the manufacturing diagram projected onto the wall. “The economic incentive is enormous though. Companies want higher efficiency and lower operational costs.”

“That is true,” Elena said. “But complex environments remain difficult for robots. Humans can improvise when unexpected situations occur. Machines usually struggle outside carefully controlled conditions.”

David nodded slowly. “So the future is probably collaboration rather than full replacement.”

“Exactly. Humans and machines will specialize in different strengths.”

Energy and Civilization

Energy availability strongly influences economic development and technological capability. Industrial societies depend on reliable electricity generation for manufacturing, communication, transportation, healthcare, and computing infrastructure. Without stable energy systems, modern civilization would experience severe disruption.

Different countries utilize different energy strategies depending on geography, natural resources, political priorities, and economic conditions. Some regions rely heavily on fossil fuels because existing infrastructure already supports those systems. Others invest aggressively in renewable energy sources such as solar, wind, hydroelectric, or geothermal power.

Nuclear energy remains controversial despite its extremely high energy density. Supporters argue that advanced nuclear reactors could provide reliable low-carbon electricity for decades. Critics focus on waste management, construction costs, and safety concerns. The long-term global energy mix will likely involve multiple technologies rather than a single universal solution.

Large-scale energy storage represents another major engineering challenge. Renewable sources often produce electricity intermittently because solar generation depends on sunlight and wind generation depends on weather conditions. Batteries, pumped hydro systems, thermal storage, and hydrogen infrastructure may all contribute to balancing future electrical grids.

Historical Reflection

Throughout human history civilizations expanded through improvements in agriculture, transportation, communication, and energy systems. Ancient trade networks connected distant regions long before modern telecommunications existed. Maritime technology enabled exploration and cultural exchange across continents.

The printing press dramatically increased information distribution. Industrial machinery transformed manufacturing capacity. Electrification changed daily life. Aviation reduced travel times across enormous distances. Digital networks created global communication systems that operate almost instantly.

Each technological transition altered social structures and economic relationships. Some professions disappeared while new industries emerged. Societies that adapted successfully often gained economic and geopolitical advantages.

Artificial Intelligence and Human Creativity

A common debate concerns whether artificial intelligence can truly be creative. Some researchers argue that machine-generated outputs merely recombine existing patterns from training data. Others claim that creativity itself may fundamentally involve recombination and abstraction.

Human creativity often depends on emotional experience, cultural context, intuition, and long-term personal goals. Machines currently lack subjective consciousness and biological experience. However, they can still generate surprising outputs that humans perceive as novel or aesthetically interesting.

The relationship between artists and technology has always evolved. Photography changed painting. Synthesizers changed music production. Digital editing transformed filmmaking. Artificial intelligence may become another tool that expands creative possibilities rather than replacing human expression entirely.

Economic Systems and Automation

Automation increases productivity by allowing more output with fewer human labor hours. Historically this often reduced production costs and increased overall economic efficiency. However, rapid automation can also destabilize labor markets if workers cannot transition quickly into new industries.

Some economists predict that artificial intelligence will primarily augment skilled workers rather than eliminate them entirely. Others fear large-scale displacement across administrative, creative, and technical professions. The actual outcome will probably vary across industries and countries.

Governments may eventually need to redesign taxation, education, and welfare systems to adapt to changing economic conditions. Lifelong learning could become increasingly important because technological change may shorten the useful lifespan of many professional skills.

Scientific Research Culture

Scientific progress depends heavily on collaboration, skepticism, replication, and open communication. Researchers publish findings so others can verify experiments and challenge conclusions. Although competition exists between institutions and corporations, scientific knowledge generally advances most effectively when information circulates widely.

Modern research increasingly depends on computational tools. Simulations model climate systems, molecular interactions, fluid dynamics, and economic behavior. Machine learning accelerates data analysis across biology, astronomy, and materials science. High-performance computing infrastructure has therefore become strategically important for many countries.

The Psychology of Information

Human psychology evolved in environments very different from modern digital communication systems. Social media platforms expose individuals to enormous quantities of information, emotional stimulation, and algorithmically selected content. This can distort perception, increase polarization, and reduce attention spans.

People often prefer emotionally satisfying narratives over nuanced analysis. Confirmation bias encourages individuals to seek information consistent with existing beliefs. Understanding these psychological tendencies is essential for improving public discourse and media literacy.

Communication systems strongly influence civilization. Societies with reliable information infrastructure generally coordinate more effectively during crises. Conversely, misinformation can create confusion and social instability.

A Fictional Scientific Report

Research Facility 12A – Internal Memorandum

Subject: Autonomous Survey Drone Evaluation

The latest autonomous survey drones completed fourteen continuous operational cycles within the desert testing region. System reliability improved by approximately nineteen percent compared to the previous hardware revision. Navigation accuracy remained stable despite significant environmental interference caused by sandstorms and electromagnetic fluctuations.

Engineers observed that decentralized coordination algorithms reduced communication overhead substantially. Individual drones adapted to terrain obstacles without requiring constant centralized instruction. Battery degradation remains the primary operational limitation during extended deployments.

Further testing is recommended before commercial deployment authorization.

Transportation in the Future

Transportation systems influence economic productivity, urban design, and environmental conditions. Railways enabled industrial expansion during the nineteenth century. Automobiles reshaped twentieth-century cities. Aviation connected global economies.

Future transportation may involve greater electrification, automation, and integration between systems. Autonomous vehicles could reduce accidents caused by human error, although reliability and regulatory challenges remain significant. High-speed rail networks may become more attractive as populations increase and urban congestion worsens.

Electric vehicles reduce local emissions but require large-scale battery manufacturing and charging infrastructure. The environmental impact therefore depends partly on how electricity itself is generated.

Space Exploration

Space exploration combines scientific curiosity, engineering ambition, geopolitical competition, and economic potential. Satellites already provide communication, navigation, weather forecasting, and environmental monitoring services essential for modern civilization.

Human missions beyond Earth remain extremely expensive and technically difficult. However, reusable rockets reduced launch costs substantially compared to earlier decades. Private companies now participate alongside national space agencies in developing launch systems, lunar missions, and long-term plans for Mars exploration.

Some researchers argue that space industry could eventually access extraterrestrial resources such as water ice, rare metals, or solar energy. Others believe Earth-based problems deserve greater priority. Both perspectives contain reasonable arguments.

Philosophical Reflection

One of the deepest philosophical questions concerns the relationship between intelligence and consciousness. Intelligence involves problem solving, pattern recognition, planning, and adaptation. Consciousness involves subjective experience and awareness. It remains unclear whether advanced artificial systems could ever possess genuine consciousness rather than simulated behavior.

Another question concerns meaning and progress. Technological capability increases rapidly, but moral and political systems evolve more slowly. Humanity possesses tools capable of enormous construction and destruction simultaneously. Long-term civilization stability may depend more on wisdom and coordination than raw technological power.

Conclusion

Human civilization currently exists during a period of unusually rapid transformation. Artificial intelligence, automation, biotechnology, advanced materials, renewable energy systems, and global communication networks are reshaping economies and cultures simultaneously. The future will likely contain extraordinary opportunities alongside serious risks.

The direction of technological development is not predetermined. Political decisions, economic incentives, cultural values, and international cooperation will influence outcomes significantly. Education, infrastructure, scientific research, and ethical reasoning therefore remain critically important.

The coming decades may determine how humanity integrates intelligent machines into civilization and whether technological progress ultimately increases stability, prosperity, and human flourishing on a global scale.
"""

# ======================
# WORD-LEVEL TOKENIZER
# ======================
class WordTokenizer:
    def __init__(self, text):
        # Simple word tokenizer - split on whitespace and basic punctuation
        self.vocab = set()
        self.word_to_idx = {}
        self.idx_to_word = {}

        # Build vocabulary from text
        words = re.findall(r"[\w']+|[.,!?;]", text.lower())
        self.vocab = sorted(set(words))

        # Add special tokens
        self.vocab = ['<unk>', '<pad>'] + self.vocab

        self.word_to_idx = {word: i for i, word in enumerate(self.vocab)}
        self.idx_to_word = {i: word for i, word in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)

        self.unk_idx = self.word_to_idx['<unk>']
        self.pad_idx = self.word_to_idx['<pad>']

    def encode(self, text):
        words = re.findall(r"[\w']+|[.,!?;]", text.lower())
        return [self.word_to_idx.get(word, self.unk_idx) for word in words]

    def decode(self, indices):
        words = [self.idx_to_word.get(i, '<unk>') for i in indices]
        # Capitalize first word and add spaces
        if words:
            words[0] = words[0].capitalize()
            # Add punctuation spacing
            text = ''
            for i, word in enumerate(words):
                if word in ['.', ',', '!', '?', ';']:
                    text = text.rstrip() + word + ' '
                else:
                    text += word + ' '
            return text.strip()
        return ''

# ======================
# NEURAL NETWORK LAYERS
# ======================
class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input):
        raise NotImplementedError

    def backward(self, output_gradient, learning_rate):
        raise NotImplementedError


class Embedding(Layer):
    """Embedding layer for words"""
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        scale = math.sqrt(1.0 / embedding_size)
        self.embeddings = [[random.gauss(0, scale) for _ in range(embedding_size)]
                          for _ in range(vocab_size)]

    def forward(self, input_indices):
        self.input_indices = input_indices
        self.output = [self.embeddings[idx] for idx in input_indices]
        # Flatten for next layer
        return [val for vec in self.output for val in vec]

    def backward(self, output_gradient, learning_rate):
        # Reshape gradient to match embeddings
        grad_per_word = len(output_gradient) // len(self.input_indices)
        for i, idx in enumerate(self.input_indices):
            start = i * grad_per_word
            end = start + grad_per_word
            grad_vec = output_gradient[start:end]
            for j in range(grad_per_word):
                self.embeddings[idx][j] -= learning_rate * grad_vec[j]

        # Input gradient is None for embeddings (input is indices)
        return None


class Dense(Layer):
    def __init__(self, input_size, output_size):
        super().__init__()
        scale = math.sqrt(2.0 / input_size)
        self.weights = [[random.gauss(0, scale) for _ in range(output_size)]
                       for _ in range(input_size)]
        self.biases = [0.0 for _ in range(output_size)]

    def forward(self, input):
        self.input = input
        self.output = [
            sum(input[i] * self.weights[i][j] for i in range(len(input))) + self.biases[j]
            for j in range(len(self.biases))
        ]
        return self.output

    def backward(self, output_gradient, learning_rate):
        for i in range(len(self.input)):
            for j in range(len(self.biases)):
                self.weights[i][j] -= learning_rate * self.input[i] * output_gradient[j]

        for j in range(len(self.biases)):
            self.biases[j] -= learning_rate * output_gradient[j]

        input_gradient = [
            sum(self.weights[i][j] * output_gradient[j] for j in range(len(self.biases)))
            for i in range(len(self.input))
        ]
        return input_gradient


# ======================
# ACTIVATION FUNCTIONS
# ======================
def tanh(x):
    return math.tanh(x)

def tanh_derivative(x):
    return 1.0 - math.tanh(x) ** 2

def softmax(x):
    max_x = max(x)
    exps = [math.exp(xi - max_x) for xi in x]
    sum_exps = sum(exps)
    if sum_exps == 0:
        return [1.0/len(x) for _ in x]
    return [ei / sum_exps for ei in exps]


class Tanh(Layer):
    def forward(self, input):
        self.input = input
        self.output = [tanh(x) for x in input]
        return self.output

    def backward(self, output_gradient, learning_rate):
        return [output_gradient[i] * tanh_derivative(self.input[i])
                for i in range(len(self.input))]


# ======================
# LOSS FUNCTION
# ======================
def cross_entropy_loss(predicted, target):
    eps = 1e-10
    return -sum(max(0, p) * t + eps for p, t in zip(predicted, target))

def cross_entropy_gradient(predicted, target):
    return [p - t for p, t in zip(predicted, target)]


# ======================
# NEURAL NETWORK
# ======================
class SimpleNN:
    def __init__(self, vocab_size, embedding_size, hidden_size, context_length):
        self.embedding = Embedding(vocab_size, embedding_size)
        self.layers = [
            self.embedding,
            Dense(embedding_size * context_length, hidden_size),
            Tanh(),
            Dense(hidden_size, vocab_size)
        ]

    def forward(self, input_indices):
        output = input_indices
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward(self, output_gradient, learning_rate):
        gradient = output_gradient
        for layer in reversed(self.layers):
            if hasattr(layer, 'backward'):
                gradient = layer.backward(gradient, learning_rate)
                if gradient is None:
                    break

    def train_step(self, input_indices, target_vec, learning_rate):
        output = self.forward(input_indices)
        probabilities = softmax(output)
        loss = cross_entropy_loss(probabilities, target_vec)
        gradient = cross_entropy_gradient(probabilities, target_vec)
        self.backward(gradient, learning_rate)
        return loss


# ======================
# LANGUAGE MODEL
# ======================
class SimpleLLM:
    def __init__(self, text, embedding_size=EMBEDDING_SIZE,
                 hidden_size=HIDDEN_SIZE, context_length=CONTEXT_LENGTH):
        self.tokenizer = WordTokenizer(text)
        self.vocab_size = self.tokenizer.vocab_size
        self.context_length = context_length
        self.embedding_size = embedding_size

        # Create neural network
        self.model = SimpleNN(
            vocab_size=self.vocab_size,
            embedding_size=embedding_size,
            hidden_size=hidden_size,
            context_length=context_length
        )

    def one_hot_encode(self, idx):
        vec = [0.0] * self.vocab_size
        vec[idx] = 1.0
        return vec

    def train_batch(self, text, batch_size=BATCH_SIZE, epochs=EPOCHS, lr=LEARNING_RATE):
        """Train with mini-batches"""
        encoded = self.tokenizer.encode(text)

        for epoch in range(epochs):
            batch_loss = 0.0
            for _ in range(batch_size):
                # Random starting position
                start = random.randint(0, len(encoded) - self.context_length - 1)
                context_indices = encoded[start:start + self.context_length]
                target_idx = encoded[start + self.context_length]

                # Target: one-hot encoded next word
                target_vec = self.one_hot_encode(target_idx)

                # Train step
                loss = self.model.train_step(context_indices, target_vec, lr)
                batch_loss += loss

            if epoch % 20 == 0:
                avg_loss = batch_loss / batch_size
                print(f"Epoch {epoch}, Avg Loss: {avg_loss:.4f}")

        return batch_loss / batch_size

    def generate_next(self, context_indices, temperature=GEN_TEMPERATURE):
        """Generate next word"""
        output = self.model.forward(context_indices)
        probabilities = softmax(output)

        # Apply temperature
        if temperature != 1.0:
            probabilities = [max(1e-10, p) for p in probabilities]
            probabilities = [p ** (1.0 / temperature) for p in probabilities]
            sum_p = sum(probabilities)
            probabilities = [p / sum_p for p in probabilities]

        # Greedy decoding (take argmax) for better coherence
        max_idx = probabilities.index(max(probabilities))
        return max_idx

    def generate_response(self, prompt, max_length=15, temperature=GEN_TEMPERATURE):
        """Generate a response to a prompt"""
        # Encode prompt
        encoded_prompt = self.tokenizer.encode(prompt)
        context = encoded_prompt[-self.context_length:] if encoded_prompt else []

        # Pad context if needed
        context = [self.tokenizer.pad_idx] * (self.context_length - len(context)) + context

        # Generate response word by word
        response_indices = []
        for _ in range(max_length):
            next_idx = self.generate_next(context, temperature)
            response_indices.append(next_idx)
            context = context[1:] + [next_idx]

            # Stop if we generate a punctuation mark
            next_word = self.tokenizer.idx_to_word.get(next_idx, '')
            if next_word in ['.', '?', '!']:
                break

        return self.tokenizer.decode(response_indices)

    def chat(self):
        """Interactive chat mode"""
        print("\n" + "=" * 60)
        print("WORD-LEVEL INTERACTIVE MODE")
        print("Type 'quit', 'exit', or 'bye' to stop")
        print("=" * 60)

        while True:
            try:
                user_input = input("\nYou: ").strip()

                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("SimpleLLM: Goodbye!")
                    break

                if not user_input:
                    continue

                # Generate response
                print("SimpleLLM:", end=" ", flush=True)
                response = self.generate_response(user_input, max_length=20, temperature=GEN_TEMPERATURE)
                print(response)

            except KeyboardInterrupt:
                print("\nSimpleLLM: Goodbye!")
                break
            except EOFError:
                break


# ======================
# MAIN EXECUTION
# ======================
if __name__ == "__main__":
    print("=" * 60)
    print("WORD-LEVEL SIMPLE LLM FROM SCRATCH")
    print("=" * 60)

    # Pre-calculate vocabulary size
    vocab_words = re.findall(r"[\w']+|[.,!?;]", TRAINING_TEXT.lower())
    vocab_size = len(set(vocab_words))

    print(f"\nVocabulary size: {vocab_size} words")
    print(f"Context length: {CONTEXT_LENGTH} words")
    print(f"Embedding size: {EMBEDDING_SIZE}")
    print(f"Hidden size: {HIDDEN_SIZE}")
    print(f"Training for {EPOCHS} epochs with batch size {BATCH_SIZE}...")
    print("This may take a minute...\n")

    start_time = time.time()

    # Create and train the model
    llm = SimpleLLM(
        TRAINING_TEXT,
        embedding_size=EMBEDDING_SIZE,
        hidden_size=HIDDEN_SIZE,
        context_length=CONTEXT_LENGTH
    )

    print(f"Actual vocabulary size: {llm.vocab_size} words")

    # Train
    final_loss = llm.train_batch(TRAINING_TEXT, batch_size=BATCH_SIZE, epochs=EPOCHS)

    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds")
    print(f"Final average loss: {final_loss:.4f}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - Starting interactive mode")
    print("=" * 60)
    print("\nTry: 'hello', 'what is your name', 'how are you', 'what is 2+2'")

    # Start interactive chat
    llm.chat()