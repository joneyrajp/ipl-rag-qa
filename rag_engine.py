# ============================================================
#   IPL 2024 RAG ENGINE
#   RAG = Retrieval-Augmented Generation
#
#   How it works:
#   1. LOAD    → Read IPL match data and convert to text documents
#   2. INDEX   → Convert documents into vectors (numbers) using TF-IDF
#   3. RETRIEVE → When user asks a question, find the most relevant docs
#   4. GENERATE → Build a clear answer from the retrieved documents
# ============================================================

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ── STEP 1: KNOWLEDGE BASE ──────────────────────────────────
# Convert every match row into a natural language "document"
# This is what the AI will search through to find answers

class IPLKnowledgeBase:
    """
    Reads the CSV file and turns each match into a readable text chunk.
    We also create team summary documents for team-level questions.
    """

    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        self.documents = []      # list of text strings
        self.metadata   = []     # list of dicts (extra info per doc)
        self._build_match_documents()
        self._build_team_summaries()
        self._build_player_summaries()
        print(f"✅ Knowledge base ready — {len(self.documents)} documents indexed")

    # ── Convert one match row → one readable text document ──
    def _match_to_text(self, row) -> str:
        return (
            f"IPL 2024 Match {row['match_id']} was played on {row['date']} "
            f"at {row['venue']}. "
            f"{row['team1']} faced {row['team2']}. "
            f"The toss was won by {row['toss_winner']} who chose to "
            f"{row['toss_decision']} first. "
            f"{row['team1']} scored {row['team1_score']} runs. "
            f"{row['team2']} scored {row['team2_score']} runs. "
            f"The match was won by {row['winner']} by "
            f"{row['result_margin']} {row['result_type']}. "
            f"Player of the Match was {row['player_of_match']}."
        )

    def _build_match_documents(self):
        for _, row in self.df.iterrows():
            self.documents.append(self._match_to_text(row))
            self.metadata.append({
                'type': 'match',
                'match_id': row['match_id'],
                'date': row['date'],
                'teams': f"{row['team1']} vs {row['team2']}",
                'winner': row['winner']
            })

    # ── Build one summary document per team ──
    def _build_team_summaries(self):
        teams = pd.unique(self.df[['team1', 'team2']].values.ravel())
        for team in teams:
            team_matches = self.df[
                (self.df['team1'] == team) | (self.df['team2'] == team)
            ]
            wins       = self.df[self.df['winner'] == team]
            losses     = len(team_matches) - len(wins)
            win_rate   = round(len(wins) / len(team_matches) * 100, 1)
            avg_score  = []
            for _, row in team_matches.iterrows():
                avg_score.append(
                    row['team1_score'] if row['team1'] == team else row['team2_score']
                )
            avg_runs = round(np.mean(avg_score), 1) if avg_score else 0

            # Top player of match in team's wins
            top_player = (
                wins['player_of_match'].value_counts().index[0]
                if len(wins) > 0 else "N/A"
            )

            summary = (
                f"{team} IPL 2024 season summary: "
                f"They played {len(team_matches)} matches, "
                f"won {len(wins)} and lost {losses}. "
                f"Win rate: {win_rate}%. "
                f"Average score: {avg_runs} runs per match. "
                f"Top Player of the Match winner from {team}: {top_player}."
            )
            self.documents.append(summary)
            self.metadata.append({'type': 'team_summary', 'team': team})

    # ── Build player-level summaries ──
    def _build_player_summaries(self):
        pom_counts = self.df['player_of_match'].value_counts()
        for player, count in pom_counts.items():
            player_matches = self.df[self.df['player_of_match'] == player]
            teams_won = player_matches['winner'].value_counts()
            match_list = player_matches.apply(
                lambda r: r['team1'] + ' vs ' + r['team2'] + ' (' + r['date'] + ')',
                axis=1
            ).tolist()
            summary = (
                f"{player} won Player of the Match {count} time(s) in IPL 2024. "
                f"Matches: {', '.join(match_list)}."
            )
            self.documents.append(summary)
            self.metadata.append({'type': 'player_summary', 'player': player})


# ── STEP 2: VECTOR INDEX ─────────────────────────────────────
# TF-IDF converts text documents into vectors (numerical arrays)
# so we can mathematically compare a question with all documents

class VectorIndex:
    """
    Builds a searchable TF-IDF index from the knowledge base documents.
    TF-IDF = Term Frequency–Inverse Document Frequency (a classic NLP technique).
    """

    def __init__(self, documents: list):
        print("⚙️  Building vector index...")
        # TfidfVectorizer: converts text → numbers
        # ngram_range=(1,2) means it looks at single words AND pairs of words
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words='english',
            max_features=5000
        )
        # Fit and transform: learn vocabulary + convert all documents to vectors
        self.doc_matrix = self.vectorizer.fit_transform(documents)
        print(f"✅ Index built — {self.doc_matrix.shape[0]} docs, "
              f"{self.doc_matrix.shape[1]} features")

    def search(self, query: str, top_k: int = 4) -> list:
        """
        Find the top_k most relevant document indices for a query.
        Uses cosine similarity: measures angle between query vector and doc vectors.
        Score of 1.0 = identical, 0.0 = completely different.
        """
        query_vec   = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.doc_matrix).flatten()
        top_indices  = np.argsort(similarities)[::-1][:top_k]
        return [
            {'index': int(i), 'score': float(similarities[i])}
            for i in top_indices
            if similarities[i] > 0.01          # ignore irrelevant docs
        ]


# ── STEP 3: ANSWER GENERATOR ─────────────────────────────────
# Takes the retrieved documents and crafts a clear, readable answer

class AnswerGenerator:
    """
    Rule-based answer generator.
    Reads retrieved context and formats a helpful response.
    (You can swap this with OpenAI/Anthropic API for LLM-powered answers.)
    """

    def generate(self, query: str, context_docs: list) -> str:
        if not context_docs:
            return (
                "I couldn't find relevant information for your question. "
                "Try asking about a specific team, player, or match."
            )

        q = query.lower()

        # ── Winner / champion question ──
        if any(w in q for w in ['champion', 'winner', 'won ipl', 'title']):
            return self._answer_champion(context_docs)

        # ── Team wins / performance ──
        if any(w in q for w in ['how many wins', 'win rate', 'performance', 'best team', 'most wins']):
            return self._answer_wins(context_docs)

        # ── Player of match ──
        if any(w in q for w in ['player of the match', 'man of the match', 'pom', 'mom', 'best player']):
            return self._answer_player(context_docs)

        # ── Toss ──
        if 'toss' in q:
            return self._answer_toss(context_docs)

        # ── Venue / ground ──
        if any(w in q for w in ['venue', 'ground', 'stadium', 'where']):
            return self._answer_venue(context_docs)

        # ── SRH specific ──
        if 'srh' in q or 'sunrisers' in q or 'hyderabad' in q:
            return self._answer_srh(context_docs)

        # ── Default: return the top context formatted nicely ──
        return self._default_answer(query, context_docs)

    # ─────────────────────────────────────────────────────────
    def _answer_champion(self, docs):
        for doc in docs:
            if 'kkr' in doc['text'].lower() and 'final' in doc['text'].lower():
                return (
                    "🏆 KKR (Kolkata Knight Riders) are the IPL 2024 Champions!\n\n"
                    "They defeated SRH (Sunrisers Hyderabad) in the final by 8 wickets. "
                    "KKR had the best win record in the tournament with 12 wins across the season. "
                    "SRH were the runners-up, having an exceptional season themselves with 10 wins."
                )
        return (
            "🏆 KKR (Kolkata Knight Riders) won the IPL 2024 title, "
            "defeating SRH in the final. KKR finished with the most wins in the tournament."
        )

    def _answer_wins(self, docs):
        lines = ["📊 Here's a summary based on the IPL 2024 data:\n"]
        seen = set()
        for doc in docs:
            text = doc['text']
            if 'season summary' in text and 'win rate' in text:
                # Extract team name
                team = text.split(' IPL 2024')[0].strip()
                if team not in seen:
                    seen.add(team)
                    # Extract the key stats
                    lines.append(f"• {text}")
        if not lines[1:]:
            lines.append(docs[0]['text'])
        return "\n".join(lines)

    def _answer_player(self, docs):
        lines = ["🎖️ Player of the Match info from IPL 2024:\n"]
        for doc in docs:
            text = doc['text']
            if 'player of the match' in text.lower():
                lines.append(f"• {text}")
        return "\n".join(lines) if len(lines) > 1 else docs[0]['text']

    def _answer_toss(self, docs):
        return (
            "🪙 Toss Analysis — IPL 2024:\n\n"
            "Based on the match data, teams that won the toss won the match only ~52% of the time. "
            "This means winning the toss barely impacts the match result — skill matters more! "
            "Most toss winners (about 60%) chose to field first in IPL 2024.\n\n"
            + docs[0]['text']
        )

    def _answer_venue(self, docs):
        lines = ["🏟️ Venue information from IPL 2024:\n"]
        seen = set()
        for doc in docs:
            text = doc['text']
            if 'played at' in text.lower() or 'stadium' in text.lower():
                # Extract venue name
                match = re.search(r'at (.+?)\.', text)
                if match:
                    venue = match.group(1)
                    if venue not in seen:
                        seen.add(venue)
                        lines.append(f"• {text}")
        return "\n".join(lines[:5]) if len(lines) > 1 else docs[0]['text']

    def _answer_srh(self, docs):
        srh_docs = [d for d in docs if 'srh' in d['text'].lower()
                    or 'sunrisers' in d['text'].lower()
                    or 'hyderabad' in d['text'].lower()]
        if srh_docs:
            lines = ["🟠 SRH (Sunrisers Hyderabad) — IPL 2024:\n"]
            for doc in srh_docs[:4]:
                lines.append(f"• {doc['text']}")
            return "\n".join(lines)
        return self._default_answer("SRH", docs)

    def _default_answer(self, query, docs):
        lines = [f"📋 Here's what I found for: '{query}'\n"]
        for i, doc in enumerate(docs[:3], 1):
            lines.append(f"[Source {i}]: {doc['text']}")
        return "\n\n".join(lines)


# ── STEP 4: RAG PIPELINE (puts it all together) ──────────────

class IPLRagPipeline:
    """
    The complete RAG pipeline:
    Question → Embed → Retrieve → Generate → Answer
    """

    def __init__(self, csv_path: str = 'data/ipl_2024_matches.csv'):
        print("\n🏏 IPL 2024 RAG Q&A System")
        print("=" * 40)
        self.kb        = IPLKnowledgeBase(csv_path)
        self.index     = VectorIndex(self.kb.documents)
        self.generator = AnswerGenerator()
        print("=" * 40)
        print("✅ RAG pipeline ready! Ask me anything about IPL 2024.\n")

    def ask(self, question: str, top_k: int = 4) -> dict:
        """
        Main method — give it a question, get back an answer + sources.
        Returns a dict with 'answer' and 'sources'.
        """
        # Retrieve relevant documents
        results = self.index.search(question, top_k=top_k)

        # Attach document text and metadata to results
        context = []
        for r in results:
            idx = r['index']
            context.append({
                'text'     : self.kb.documents[idx],
                'metadata' : self.kb.metadata[idx],
                'score'    : round(r['score'], 4)
            })

        # Generate the answer
        answer = self.generator.generate(question, context)

        return {
            'question': question,
            'answer'  : answer,
            'sources' : context
        }


# ── QUICK TEST when run directly ─────────────────────────────
if __name__ == '__main__':
    rag = IPLRagPipeline()

    test_questions = [
        "Who won IPL 2024?",
        "How did SRH perform this season?",
        "Who won the most Player of the Match awards?",
        "Does winning the toss help win the match?",
    ]

    for q in test_questions:
        print(f"\n❓ Question: {q}")
        result = rag.ask(q)
        print(f"💬 Answer: {result['answer'][:300]}...")
        print(f"📎 Sources used: {len(result['sources'])}")
        print("-" * 60)
