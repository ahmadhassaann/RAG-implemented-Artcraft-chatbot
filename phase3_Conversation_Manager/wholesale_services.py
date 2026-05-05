from __future__ import annotations

import os
import re
import smtplib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


PRICE_RANGE_RE = re.compile(r"PKR\s*([\d,]+(?:\.\d+)?)\s*(?:[-–—to]+\s*([\d,]+(?:\.\d+)?))?", re.IGNORECASE)
QUANTITY_RE = re.compile(r"\b(\d{1,5})\b")

BUSINESS_NAME = "Craft Stationery World"
EASYPAISA_NUMBER = "0300-1234567"
ORDERS_EMAIL = "orders@craftstatworld.pk"
SUPPORT_PHONE = "0321-9876543"
BUSINESS_HOURS = "Mon-Sat, 9am-6pm PKT"
DEFAULT_GST_RATE = 0.15


@dataclass
class QuoteLine:
    item_name: str
    quantity: int
    unit_price: float
    source_file: str
    source_title: str
    source_category: str
    source_excerpt: str

    @property
    def line_total(self) -> float:
        return self.quantity * self.unit_price


@dataclass
class QuoteResult:
    lines: List[QuoteLine]
    subtotal: float
    shipping: float
    tax: float
    total: float
    source_documents: List[str]

    @property
    def summary_lines(self) -> List[str]:
        return [
            f"{line.quantity} x {line.item_name} @ PKR {line.unit_price:.2f} = PKR {line.line_total:.2f}"
            for line in self.lines
        ]


@dataclass
class EmailDispatchResult:
    sent: bool
    mode: str
    customer_message_path: Optional[str] = None
    ceo_message_path: Optional[str] = None
    error: Optional[str] = None


class WholesaleBillingCalculator:
    @staticmethod
    def format_currency(value: float) -> str:
        return f"PKR {value:,.2f}"

    @staticmethod
    def extract_quantity(text: str, default: int = 1) -> int:
        matches = [int(match.group(1)) for match in QUANTITY_RE.finditer(text)]
        if not matches:
            return default
        for quantity in matches:
            if quantity > 0:
                return quantity
        return default

    @staticmethod
    def extract_unit_price(text: str) -> Optional[float]:
        match = PRICE_RANGE_RE.search(text)
        if not match:
            return None
        lower = float(match.group(1).replace(",", ""))
        upper_text = match.group(2)
        if upper_text:
            upper = float(upper_text.replace(",", ""))
            return round((lower + upper) / 2.0, 2)
        return round(lower, 2)

    @staticmethod
    def calculate_subtotal(lines: Sequence[QuoteLine]) -> float:
        return round(sum(line.line_total for line in lines), 2)

    @staticmethod
    def calculate_total(subtotal: float, shipping: float = 0.0, tax: float = 0.0) -> float:
        return round(subtotal + shipping + tax, 2)

    def build_quote_line(
        self,
        *,
        item_name: str,
        query_text: str,
        source_file: str,
        source_title: str,
        source_category: str,
        source_excerpt: str,
        quantity: Optional[int] = None,
        unit_price: Optional[float] = None,
    ) -> QuoteLine:
        resolved_quantity = quantity if quantity is not None else self.extract_quantity(query_text, default=1)
        resolved_unit_price = unit_price if unit_price is not None else self.extract_unit_price(source_excerpt or query_text)
        if resolved_unit_price is None:
            raise ValueError(f"Could not determine a unit price for {item_name}")
        return QuoteLine(
            item_name=item_name,
            quantity=resolved_quantity,
            unit_price=resolved_unit_price,
            source_file=source_file,
            source_title=source_title,
            source_category=source_category,
            source_excerpt=source_excerpt,
        )

    def build_quote(self, lines: Sequence[QuoteLine], shipping: float = 0.0, tax: float = 0.0) -> QuoteResult:
        subtotal = self.calculate_subtotal(lines)
        total = self.calculate_total(subtotal, shipping=shipping, tax=tax)
        source_documents = []
        for line in lines:
            if line.source_file not in source_documents:
                source_documents.append(line.source_file)
        return QuoteResult(
            lines=list(lines),
            subtotal=subtotal,
            shipping=shipping,
            tax=tax,
            total=total,
            source_documents=source_documents,
        )


class WholesaleCRMStore:
    def __init__(self, db_path: str | Path | None = None):
        default_path = Path(__file__).resolve().parent / "crm" / "wholesale_orders.sqlite3"
        self.db_path = Path(db_path) if db_path else default_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    phone TEXT,
                    email TEXT UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT UNIQUE NOT NULL,
                    session_id TEXT,
                    customer_email TEXT NOT NULL,
                    customer_name TEXT NOT NULL,
                    phone TEXT,
                    shipping_address TEXT,
                    items TEXT NOT NULL,
                    subtotal REAL NOT NULL,
                    tax_rate REAL NOT NULL DEFAULT 0.15,
                    tax_amount REAL NOT NULL DEFAULT 0,
                    shipping REAL NOT NULL,
                    tax REAL NOT NULL,
                    total REAL NOT NULL,
                    source_documents TEXT,
                    status TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    cancelled_at TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    recipient_type TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    details TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT UNIQUE NOT NULL,
                    conversation_state TEXT NOT NULL,
                    order_step INTEGER DEFAULT 0,
                    order_data TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )
                """
            )

            self._migrate_orders_table(connection)
            self._migrate_session_table(connection)

    @staticmethod
    def _has_column(connection: sqlite3.Connection, table: str, column: str) -> bool:
        rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
        return any(row[1] == column for row in rows)

    def _migrate_orders_table(self, connection: sqlite3.Connection) -> None:
        migrations = [
            ("session_id", "ALTER TABLE orders ADD COLUMN session_id TEXT"),
            ("shipping_address", "ALTER TABLE orders ADD COLUMN shipping_address TEXT"),
            ("tax_rate", "ALTER TABLE orders ADD COLUMN tax_rate REAL NOT NULL DEFAULT 0.15"),
            ("tax_amount", "ALTER TABLE orders ADD COLUMN tax_amount REAL NOT NULL DEFAULT 0"),
            ("cancelled_at", "ALTER TABLE orders ADD COLUMN cancelled_at TEXT"),
        ]
        for column, statement in migrations:
            if not self._has_column(connection, "orders", column):
                connection.execute(statement)

    @staticmethod
    def _migrate_session_table(connection: sqlite3.Connection) -> None:
        """Ensure conversation_sessions table has all required columns."""
        if not WholesaleCRMStore._has_column(connection, "conversation_sessions", "expires_at"):
            connection.execute("ALTER TABLE conversation_sessions ADD COLUMN expires_at TEXT")

    def next_order_id(self) -> str:
        date_token = datetime.now(timezone.utc).strftime("%Y%m%d")
        prefix = f"CSW-{date_token}-"
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT order_id FROM orders WHERE order_id LIKE ? ORDER BY id DESC LIMIT 200",
                (f"{prefix}%",),
            ).fetchall()
        max_counter = 0
        for row in rows:
            value = (row["order_id"] if isinstance(row, sqlite3.Row) else row[0]) or ""
            tail = value.rsplit("-", 1)[-1]
            if tail.isdigit():
                max_counter = max(max_counter, int(tail))
        return f"{prefix}{max_counter + 1:04d}"

    def upsert_customer(self, name: str, phone: str | None, email: str | None) -> None:
        if not email:
            return
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            existing = connection.execute("SELECT id FROM customers WHERE email = ?", (email,)).fetchone()
            if existing:
                connection.execute(
                    """
                    UPDATE customers
                    SET name = ?, phone = COALESCE(?, phone), updated_at = ?
                    WHERE email = ?
                    """,
                    (name, phone, timestamp, email),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO customers (name, phone, email, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (name, phone, email, timestamp, timestamp),
                )

    def record_order(
        self,
        *,
        order_id: str,
        session_id: str | None,
        customer_name: str,
        phone: str | None,
        email: str | None,
        shipping_address: str | None,
        items: str,
        subtotal: float,
        tax_rate: float,
        tax_amount: float,
        shipping: float,
        tax: float,
        total: float,
        source_documents: Sequence[str],
        status: str = "confirmed",
        channel: str = "chat",
    ) -> None:
        if email:
            self.upsert_customer(customer_name, phone, email)
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO orders (
                    order_id, session_id, customer_email, customer_name, phone, shipping_address, items,
                    subtotal, tax_rate, tax_amount, shipping, tax, total, source_documents,
                    status, channel, created_at, cancelled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    order_id,
                    session_id,
                    email or "",
                    customer_name,
                    phone,
                    shipping_address,
                    items,
                    subtotal,
                    tax_rate,
                    tax_amount,
                    shipping,
                    tax,
                    total,
                    ", ".join(source_documents),
                    status,
                    channel,
                    timestamp,
                ),
            )

    def list_orders_for_session(self, session_id: str, status: str = "confirmed") -> List[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM orders
                WHERE session_id = ? AND status = ?
                ORDER BY created_at DESC
                """,
                (session_id, status),
            ).fetchall()
        return [dict(row) for row in rows]

    def cancel_order(self, order_id: str) -> bool:
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            result = connection.execute(
                """
                UPDATE orders
                SET status = 'cancelled', cancelled_at = ?
                WHERE order_id = ? AND status != 'cancelled'
                """,
                (timestamp, order_id),
            )
        return result.rowcount > 0

    def update_order_email(self, order_id: str, email: str) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                "UPDATE orders SET customer_email = ? WHERE order_id = ?",
                (email, order_id),
            )
        return result.rowcount > 0

    def update_order_phone(self, order_id: str, phone: str) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                "UPDATE orders SET phone = ? WHERE order_id = ?",
                (phone, order_id),
            )
        return result.rowcount > 0

    def update_order_address(self, order_id: str, address: str) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                "UPDATE orders SET shipping_address = ? WHERE order_id = ?",
                (address, order_id),
            )
        return result.rowcount > 0

    def record_notification(
        self,
        *,
        order_id: str,
        recipient: str,
        recipient_type: str,
        mode: str,
        status: str,
        details: str | None = None,
    ) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO notifications (order_id, recipient, recipient_type, mode, status, details, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (order_id, recipient, recipient_type, mode, status, details, timestamp),
            )

    def get_order(self, order_id: str) -> Optional[dict]:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        return dict(row) if row else None

    def save_conversation_session(
        self,
        *,
        session_id: str,
        conversation_state: str,
        order_step: int,
        order_data: str | None = None,
    ) -> None:
        """Save conversation session state to database for recovery."""
        import json
        from datetime import timedelta
        
        timestamp = datetime.now(timezone.utc).isoformat()
        expires_at = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()
        
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT id FROM conversation_sessions WHERE session_id = ?",
                (session_id,)
            ).fetchone()
            
            if existing:
                connection.execute(
                    """
                    UPDATE conversation_sessions
                    SET conversation_state = ?, order_step = ?, order_data = ?, updated_at = ?, expires_at = ?
                    WHERE session_id = ?
                    """,
                    (conversation_state, order_step, order_data, timestamp, expires_at, session_id),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO conversation_sessions 
                    (session_id, conversation_state, order_step, order_data, created_at, updated_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, conversation_state, order_step, order_data, timestamp, timestamp, expires_at),
                )

    def load_conversation_session(self, session_id: str) -> Optional[dict]:
        """Load conversation session state from database."""
        timestamp = datetime.now(timezone.utc).isoformat()
        
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM conversation_sessions WHERE session_id = ? AND expires_at > ?",
                (session_id, timestamp)
            ).fetchone()
        
        return dict(row) if row else None

    def cleanup_expired_sessions(self) -> int:
        """Delete expired sessions and return count deleted."""
        timestamp = datetime.now(timezone.utc).isoformat()
        
        with self._connect() as connection:
            result = connection.execute(
                "DELETE FROM conversation_sessions WHERE expires_at <= ?",
                (timestamp,)
            )
        return result.rowcount


class WholesaleEmailService:
    def __init__(self, outbox_dir: str | Path | None = None):
        self.smtp_host = os.getenv("ARTCRAFT_SMTP_HOST", "")
        self.smtp_port = int(os.getenv("ARTCRAFT_SMTP_PORT", "587"))
        self.smtp_username = os.getenv("ARTCRAFT_SMTP_USERNAME", "")
        self.smtp_password = os.getenv("ARTCRAFT_SMTP_PASSWORD", "")
        self.use_tls = os.getenv("ARTCRAFT_SMTP_USE_TLS", "1") == "1"
        self.from_email = os.getenv("ARTCRAFT_SMTP_FROM", self.smtp_username or "orders@crafts-stationary-world.local")
        self.ceo_email = os.getenv("ARTCRAFT_CEO_EMAIL", "")
        self.outbox_dir = Path(outbox_dir) if outbox_dir else Path(__file__).resolve().parent / "outbox"
        self.outbox_dir.mkdir(parents=True, exist_ok=True)

    def _build_message(self, *, subject: str, sender: str, recipient: str, body: str) -> EmailMessage:
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = sender
        message["To"] = recipient
        message.set_content(body)
        return message

    def _write_outbox_message(self, label: str, message: EmailMessage) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        file_path = self.outbox_dir / f"{timestamp}_{safe_label}.eml"
        file_path.write_text(message.as_string(), encoding="utf-8")
        return str(file_path)

    def send_order_confirmation(
        self,
        *,
        order_id: str,
        customer_name: str,
        customer_email: str,
        order_summary: str,
        ceo_email: str | None = None,
    ) -> EmailDispatchResult:
        subject = f"Crafts Stationary World Order Confirmed - {order_id}"
        body = (
            f"Dear {customer_name},\n\n"
            f"Your order has been confirmed.\n\n{order_summary}\n\n"
            "If you need any correction, reply to this email or contact our support team.\n\n"
            "Regards,\nCrafts Stationary World"
        )

        customer_message = self._build_message(
            subject=subject,
            sender=self.from_email,
            recipient=customer_email,
            body=body,
        )

        ceo_target = ceo_email or self.ceo_email
        ceo_body = (
            f"New order confirmed: {order_id}\n"
            f"Customer: {customer_name} <{customer_email}>\n\n"
            f"{order_summary}\n"
        )
        ceo_message = self._build_message(
            subject=f"New Order Alert - {order_id}",
            sender=self.from_email,
            recipient=ceo_target or self.from_email,
            body=ceo_body,
        )

        if not self.smtp_host:
            customer_path = self._write_outbox_message(f"customer_{order_id}", customer_message)
            ceo_path = self._write_outbox_message(f"ceo_{order_id}", ceo_message)
            return EmailDispatchResult(sent=True, mode="outbox", customer_message_path=customer_path, ceo_message_path=ceo_path)

        try:
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=20) as smtp:
                if self.use_tls:
                    smtp.starttls()
                if self.smtp_username:
                    smtp.login(self.smtp_username, self.smtp_password)
                smtp.send_message(customer_message)
                if ceo_target:
                    smtp.send_message(ceo_message)
            return EmailDispatchResult(sent=True, mode="smtp")
        except Exception as exc:  # pragma: no cover - depends on external SMTP configuration
            customer_path = self._write_outbox_message(f"customer_{order_id}_fallback", customer_message)
            ceo_path = self._write_outbox_message(f"ceo_{order_id}_fallback", ceo_message)
            return EmailDispatchResult(
                sent=False,
                mode="fallback_outbox",
                customer_message_path=customer_path,
                ceo_message_path=ceo_path,
                error=str(exc),
            )


class WholesaleQuoteBuilder:
    def build_quote_from_retrieval(self, query: str, retrieved_items: Sequence[object]) -> Optional[QuoteResult]:
        calculator = WholesaleBillingCalculator()
        quote_lines: List[QuoteLine] = []

        for item in retrieved_items:
            chunk = getattr(item, "chunk", None)
            if chunk is None:
                continue
            item_name = getattr(chunk, "title", None) or getattr(chunk, "category", None) or chunk.source_file
            source_excerpt = chunk.text.replace("\n", " ").strip()
            source_excerpt = source_excerpt[:1000]
            try:
                quote_line = calculator.build_quote_line(
                    item_name=item_name,
                    query_text=query,
                    source_file=chunk.source_file,
                    source_title=getattr(chunk, "title", ""),
                    source_category=getattr(chunk, "category", "Unknown"),
                    source_excerpt=source_excerpt,
                )
            except ValueError:
                continue
            quote_lines.append(quote_line)
            if len(quote_lines) >= 2:
                break

        if not quote_lines:
            return None
        return calculator.build_quote(quote_lines)
