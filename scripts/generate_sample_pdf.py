"""Reproducible generator for `data/sample_docs/architecture_decisions_adr.pdf`."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer


def build_pdf(output_path: Path = Path("data/sample_docs/architecture_decisions_adr.pdf")) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="NovaPay Architecture Decision Records (ADRs)",
        author="NovaPay Architecture Guild",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("ADRTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#102A43"), spaceAfter=10)
    h2_style = ParagraphStyle("ADRH2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#1E3A5F"), spaceBefore=14, spaceAfter=6)
    body_style = ParagraphStyle("ADRBody", parent=styles["BodyText"], fontSize=9.8, leading=14, textColor=colors.HexColor("#243B53"))
    story = [
        Paragraph("NovaPay Architecture Decision Records (ADR Compendium)", title_style),
        Paragraph("Document ID: NP-ARCH-012 | Owner: Architecture Guild | Last Reviewed: 2026-12-10", body_style),
        Spacer(1, 8),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1")),
        Spacer(1, 10),
        Paragraph("ADR-012: Vector Database Selection for Internal Knowledge Search (Qdrant vs pgvector)", h2_style),
        Paragraph("<b>Status:</b> Accepted (2026-09-14). <b>Context:</b> NovaPay needed a production vector store for internal engineering runbooks, HR policies, and ADRs combining semantic similarity with exact matching of error codes (e.g., ERR-PG-4029) and expense codes (e.g., EXP-TRV-05).", body_style),
        Spacer(1, 5),
        Paragraph("<b>Decision:</b> Select <b>Qdrant</b> for the standalone hybrid RAG service because it natively supports named dense vectors, server-side IDF sparse BM25 vectors, and Reciprocal Rank Fusion (RRF) inside a single query_points API call, with optional embedded local mode for CI unit tests. pgvector remains approved for smaller transactional apps that already keep strict relational foreign keys in PostgreSQL.", body_style),
        Spacer(1, 6),
        Paragraph("ADR-015: Kafka Partitioning Strategy for Payment Settlement Events", h2_style),
        Paragraph("<b>Status:</b> Accepted (2026-10-02). <b>Context:</b> Unordered settlement events caused occasional reconciliation retries in Ledger Balance Guard (LBG).", body_style),
        Spacer(1, 5),
        Paragraph("<b>Decision:</b> Partition topic <code>payments.settlement.v2</code> by <code>merchant_account_id</code> using <b>24 partitions</b> with a replication factor of 3 and <code>min.insync.replicas=2</code>. Consumers must commit offsets only after idempotent PostgreSQL persistence completes. Expected throughput headroom is 12,000 events/sec before partition rebalancing is required.", body_style),
        Spacer(1, 6),
        Paragraph("ADR-018: Blue/Green Releases for Checkout Microservices", h2_style),
        Paragraph("<b>Status:</b> Accepted (2026-11-12). <b>Context:</b> Rolling updates intermittently surfaced schema mismatch warnings during database column migrations.", body_style),
        Spacer(1, 5),
        Paragraph("<b>Decision:</b> Adopt expand-and-contract database migrations paired with Argo Rollouts blue/green deployment slots. Traffic shifts from blue to green only after automated synthetic checkout smoke tests pass and p95 latency stays under <b>350 ms</b> across 5 minutes. Old blue pods remain warm for 30 minutes to allow sub-second traffic reversal without container pull delay.", body_style),
    ]
    doc.build(story)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    build_pdf()
