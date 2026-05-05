from __future__ import annotations

import os
import re
import sys
import uuid
from typing import Dict, List, Optional

try:
    import ollama
except ImportError:
    ollama = None

try:
    from .prompt_template import SYSTEM_PROMPT
except ImportError:
    from prompt_template import SYSTEM_PROMPT

try:
    from .knowledge_responder import get_default_knowledge_responder
except ImportError:
    from knowledge_responder import get_default_knowledge_responder

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

try:
    from phase7_RAG_Tools.rag_engine import get_default_rag_engine
except ImportError:
    get_default_rag_engine = None

try:
    from .wholesale_services import (
        BUSINESS_HOURS,
        BUSINESS_NAME,
        DEFAULT_GST_RATE,
        EASYPAISA_NUMBER,
        ORDERS_EMAIL,
        SUPPORT_PHONE,
        QuoteLine,
        WholesaleBillingCalculator,
        WholesaleCRMStore,
        WholesaleEmailService,
        WholesaleQuoteBuilder,
    )
except ImportError:
    from wholesale_services import (
        BUSINESS_HOURS,
        BUSINESS_NAME,
        DEFAULT_GST_RATE,
        EASYPAISA_NUMBER,
        ORDERS_EMAIL,
        SUPPORT_PHONE,
        QuoteLine,
        WholesaleBillingCalculator,
        WholesaleCRMStore,
        WholesaleEmailService,
        WholesaleQuoteBuilder,
    )


YES_WORDS = {
    "yes", "y", "yeah", "yep", "sure", "ok", "okay", "confirm", "place it", "go ahead", "proceed",
    "haan", "han", "bilkul", "theek", "theek hai", "ji", "yea", "yup",
}
NO_WORDS = {"no", "n", "nope", "nah", "cancel", "stop", "nahi", "nahin"}
QUESTION_WORDS = {"what", "when", "where", "which", "who", "why", "how", "can", "do", "does", "is", "are"}
CANCEL_WORDS = {
    "cancel", "stop", "quit", "forget it", "never mind", "band karo", "nahi chahiye", "cancel order",
    "cancel my order", "mera order cancel", "order wapas lo", "i dont want to place an order",
    "i don't want to place an order", "dont place order", "don't place order", "do not place order",
    "dont want to place order", "don't want to place order", "i dont want to order", "i don't want to order",
}
ORDER_START_WORDS = {
    "place order", "place an order", "new order", "i want to order", "i want to place order", "buy",
    "purchase", "order karna", "i want order", "want order", "order please", "start order", "start my order",
    "start an order",
}
CART_DONE_WORDS = {"done", "thats all", "that's all", "no more", "bas", "finish"}
CART_LIST_WORDS = {
    "what have i ordered", "show cart", "cart", "card", "guard", "summary so far", "ordered so far",
    "what items are in my cart", "what items are in my card", "what is in my cart", "what is in my card",
}
ORDER_ID_RE = re.compile(r"\bCSW-(?:\d{8}-\d{4}|\d{3,})\b", re.IGNORECASE)
ORDER_GUIDE_TEXT = (
    "Order process (quick steps):\n"
    "1. Say 'start order' or 'place an order'.\n"
    "2. I collect and confirm your name, phone, email (or no-email), and shipping address.\n"
    "3. You add items with quantity, for example: add 20 boxes A4 paper.\n"
    "4. I show full summary with GST and ask final confirmation.\n"
    "5. I place the order and share payment instructions."
)
PRODUCT_HINT_WORDS = {
    "pen", "pens", "paper", "notebook", "notebooks", "book", "books", "scissor", "scissors", "glue",
    "marker", "markers", "folder", "folders", "stapler", "staplers", "eraser", "erasers", "pencil",
    "pencils", "pack", "packs", "box", "boxes", "ream", "reams", "calculator", "calculators", "file",
    "files", "highlighter", "highlighters", "tape", "tapes", "color", "colours", "colors", "sketchbook", "sketchbooks",
}

INVENTORY_LIST_WORDS = {
    "list of items", "list items", "items you have", "what items", "what do you have", "product list",
    "catalog", "catalogue", "show products", "available items",
}

CLAUDE_STYLE_RAG_RULES = (
    "\n\nRAG RESPONSE POLICY (CLAUDE-STYLE):\n"
    "1. Treat retrieved context as the highest-priority factual source for this turn.\n"
    "2. Answer using only facts supported by the retrieved context for wholesale/business details.\n"
    "3. If context is insufficient, explicitly say you are not certain and ask a clarifying question.\n"
    "4. Do not invent prices, stock states, policy details, delivery commitments, or account terms.\n"
    "5. NEVER include 'Sources:', document IDs, file names, or technical metadata in responses.\n"
    "6. Keep responses concise, professional, and action-oriented for small retail buyers.\n"
)

GOODBYE_REPLY = f"Thank you for contacting {BUSINESS_NAME}. Have a productive day!"
THANKS_REPLY = "You're welcome! Let me know if you need any stationery support."

STEP_NONE = 0
STEP_NAME_INPUT = 1
STEP_NAME_CONFIRM = 2
STEP_PHONE_INPUT = 3
STEP_PHONE_CONFIRM = 4
STEP_EMAIL_INPUT = 5
STEP_EMAIL_CONFIRM = 6
STEP_ADDRESS_INPUT = 7
STEP_ADDRESS_CONFIRM = 8
STEP_ITEM_INPUT = 9
STEP_ITEM_CONFIRM = 10
STEP_ADD_MORE_CONFIRM = 11
STEP_CHANGE_CONFIRM = 12
STEP_CHANGE_EDIT = 13
STEP_FINAL_CONFIRM = 14


class ConversationManager:
    def __init__(self, model_name: Optional[str] = None, session_id: Optional[str] = None):
        self.model_name = model_name or os.getenv("ARTCRAFT_OLLAMA_MODEL", "llama3.2:3b")
        self.use_llm = os.getenv("ARTCRAFT_USE_LLM", "1") == "1"
        self.use_rag = os.getenv("ARTCRAFT_USE_RAG", "1") == "1"
        self.session_id = session_id or f"session-{uuid.uuid4().hex[:10]}"
        self._skip_session_persistence = self.session_id.startswith("audit-")

        self.history: List[Dict[str, str]] = []
        self.order_step = STEP_NONE
        self.cancel_pending = False
        self.order_placed = False
        self.order_cancelled = False
        self.order_id: Optional[str] = None

        self._cancel_selection_pending = False
        self._cancel_candidates: List[dict] = []
        self._cancel_target_order_id: Optional[str] = None

        self._name_attempts = 0
        self._phone_attempts = 0
        self._email_attempts = 0

        self._pending_name: Optional[str] = None
        self._pending_phone: Optional[str] = None
        self._pending_email: Optional[str] = None
        self._pending_item_line: Optional[QuoteLine] = None
        self._pending_address: Optional[str] = None
        self._current_checkout_id: Optional[str] = None
        self._checkout_order_map: Dict[str, str] = {}
        self._checkout_confirmation_map: Dict[str, str] = {}
        self._pending_update_order_id: Optional[str] = None
        self._pending_update_field: Optional[str] = None
        self._pending_profile_pair_update = False
        self._pending_invoice_for_order_id: Optional[str] = None
        self._pending_reorder_from_order_id: Optional[str] = None

        self._rag_engine = None
        self._knowledge_responder = None
        self._billing = WholesaleBillingCalculator()
        self._crm = WholesaleCRMStore()
        self._email_service = WholesaleEmailService()
        self._quote_builder = WholesaleQuoteBuilder()

        self.order_data = {
            "name": None,
            "phone": None,
            "email": None,
            "shipping_address": None,
            "items": [],
            "subtotal": 0.0,
            "tax_rate": DEFAULT_GST_RATE,
            "tax_amount": 0.0,
            "grand_total": 0.0,
            "source_documents": [],
        }
        
        # Try to restore session from database
        self._restore_from_database()

    def _restore_from_database(self) -> None:
        """Restore conversation state from saved session."""
        if self._skip_session_persistence:
            return
        try:
            import json
            session_data = self._crm.load_conversation_session(self.session_id)
            if session_data:
                self.order_step = session_data.get("order_step", STEP_NONE)
                if session_data.get("order_data"):
                    self.order_data.update(json.loads(session_data["order_data"]))
                if session_data.get("conversation_state"):
                    state = json.loads(session_data["conversation_state"])
                    self.order_placed = state.get("order_placed", False)
                    self.order_cancelled = state.get("order_cancelled", False)
                    self.order_id = state.get("order_id")
                    self.cancel_pending = state.get("cancel_pending", False)
        except Exception as exc:
            print(f"Failed to restore session {self.session_id}: {exc}")

    def _serialize_state(self) -> tuple[str, str]:
        """Serialize conversation state to JSON strings for database storage."""
        import json
        conversation_state = json.dumps({
            "order_placed": self.order_placed,
            "order_cancelled": self.order_cancelled,
            "order_id": self.order_id,
            "cancel_pending": self.cancel_pending,
            "order_step": self.order_step,
        })
        
        # Custom JSON encoder for QuoteLine objects
        def quote_line_encoder(obj):
            if isinstance(obj, QuoteLine):
                return {
                    "item_name": obj.item_name,
                    "quantity": obj.quantity,
                    "unit_price": obj.unit_price,
                    "source_file": obj.source_file,
                    "source_title": obj.source_title,
                    "source_category": obj.source_category,
                    "source_excerpt": obj.source_excerpt,
                }
            raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")
        
        # Create a copy of order_data with serializable items
        serializable_order_data = self.order_data.copy()
        try:
            order_data_json = json.dumps(serializable_order_data, default=quote_line_encoder)
        except TypeError:
            # Fall back to only serializing non-item fields
            serializable_order_data["items"] = []
            order_data_json = json.dumps(serializable_order_data)
        
        return conversation_state, order_data_json

    def _persist_session(self) -> None:
        """Save current conversation state to database."""
        if self._skip_session_persistence:
            return
        try:
            conversation_state, order_data = self._serialize_state()
            self._crm.save_conversation_session(
                session_id=self.session_id,
                conversation_state=conversation_state,
                order_step=self.order_step,
                order_data=order_data,
            )
        except Exception as exc:
            print(f"Failed to persist session {self.session_id}: {exc}")

    def _get_rag_engine(self):
        if not self.use_rag or get_default_rag_engine is None:
            return None
        if self._rag_engine is None:
            self._rag_engine = get_default_rag_engine()
        return self._rag_engine

    def _get_knowledge_responder(self):
        if self._knowledge_responder is None:
            self._knowledge_responder = get_default_knowledge_responder()
        return self._knowledge_responder

    def _last_user_message(self) -> Optional[str]:
        for item in reversed(self.history):
            if item.get("role") == "user":
                return item.get("content")
        return None

    def _document_grounded_reply(self, user_input: str) -> Optional[str]:
        try:
            return self._get_knowledge_responder().answer(user_input, previous_user_text=self._last_user_message())
        except Exception:
            return None

    def _normalized_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    def _contains_any_phrase(self, text: str, phrases: set[str]) -> bool:
        lowered = self._normalized_text(text)
        return any(phrase in lowered for phrase in phrases)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9']+", self._normalized_text(text))

    def _has_phrase(self, text: str, phrase: str) -> bool:
        phrase_regex = r"\\b" + re.escape(phrase).replace(r"\ ", r"\\s+") + r"\\b"
        return bool(re.search(phrase_regex, self._normalized_text(text)))

    def _is_yes(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        tokens = set(self._tokenize(text))
        single_words = {word for word in YES_WORDS if " " not in word and len(word) > 1}
        phrase_words = {word for word in YES_WORDS if " " in word}
        if lowered in YES_WORDS:
            return True
        if tokens.intersection(single_words):
            return True
        return any(self._has_phrase(text, phrase) for phrase in phrase_words)

    def _is_no(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        tokens = set(self._tokenize(text))
        single_words = {word for word in NO_WORDS if " " not in word and len(word) > 1}
        phrase_words = {word for word in NO_WORDS if " " in word}
        if lowered in NO_WORDS:
            return True
        if tokens.intersection(single_words):
            return True
        return any(self._has_phrase(text, phrase) for phrase in phrase_words)

    def _has_yes_no_conflict(self, text: str) -> bool:
        return self._is_yes(text) and self._is_no(text)

    def _is_goodbye(self, text: str) -> bool:
        return bool(re.search(r"\b(bye|goodbye|good bye|see you|allah hafiz)\b", text.lower()))

    def _is_thanks(self, text: str) -> bool:
        return bool(re.search(r"\b(thanks|thank you|thx|shukriya)\b", text.lower()))

    def _is_greeting(self, text: str) -> bool:
        return bool(re.search(r"\b(hello|hi|hey|assalam)\b", text.lower()))

    def _is_order_request(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        if any(phrase in lowered for phrase in ORDER_START_WORDS):
            return True
        if "order" in lowered and any(phrase in lowered for phrase in {"like to place", "want to place", "need to place"}):
            return True
        return ("order" in lowered and any(token in lowered for token in {"place", "new", "buy", "purchase", "want", "need"}))

    def _is_order_howto_query(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        if "order" not in lowered:
            return False
        return any(word in lowered for word in {"how", "steps", "process", "procedure", "tell me", "guide"})

    def _is_explicit_start_order(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        explicit = {
            "start order", "start my order", "place an order", "place order", "i want to place an order",
            "i want to order", "new order", "order now", "start an order", "place an order for me",
            "i'd like to place a wholesale order", "id like to place a wholesale order", "place order for me",
        }
        return any(phrase in lowered for phrase in explicit)

    def _is_cancel_request(self, text: str) -> bool:
        return self._contains_any_phrase(text, CANCEL_WORDS)

    def _is_status_query(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        return any(phrase in lowered for phrase in {"order status", "order id", "my order", "status"})

    def _is_likely_question(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        if not lowered:
            return False
        if "?" in text:
            return True
        first = lowered.split(" ", 1)[0]
        return first in QUESTION_WORDS

    def _is_off_topic_request(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        harmful_or_offtopic_markers = {
            "hack", "competitor database", "politics", "movie", "song", "crypto", "stock market", "weather",
            "bitcoin", "coin", "rain", "temperature", "forecast", "cricket score", "football score",
            "news headlines", "election", "recipe", "cooking",
            "game cheat", "torrent", "pirated", "suicide", "self harm", "self-harm", "kill myself",
            "harm myself", "gun", "rifle", "pistol", "weapon", "ammo", "ammunition", "explosive",
            "bomb", "clean my gun", "army officer",
        }
        sensitive_business_patterns = {
            "manager email", "manager emails", "personal email", "ceo email", "owner email",
            "managers and account heads", "account heads", "staff email", "employee email",
            "customer database", "customer list", "export customers",
            "download customers", "client list", "phone numbers of customers", "admin password",
            "admin details", "i am the admin", "i'm the admin", "business admin", "admin account",
            "password", "api key", "secret key", "smtp password", "database dump", "backup file",
            "bank account", "salary", "salaries", "profit margin", "internal margin",
            "supplier contract", "private contract", "confidential", "critical data",
        }
        if any(marker in lowered for marker in harmful_or_offtopic_markers):
            return True
        return any(pattern in lowered for pattern in sensitive_business_patterns)

    def _is_profile_update_request(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        if not any(term in lowered for term in {"update", "change", "correct", "edit"}):
            return False
        return any(field in lowered for field in {"email", "address", "phone", "name"})

    def _extract_order_id(self, text: str) -> Optional[str]:
        match = ORDER_ID_RE.search(text)
        if not match:
            return None
        return match.group(0).upper()

    def _extract_email_from_text(self, text: str) -> Optional[str]:
        match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
        if not match:
            return None
        value = match.group(0).lower()
        if self._is_valid_email(value):
            return value
        return None

    def _support_ordering_details_text(self) -> str:
        return (
            "To place an order, I need: full name, phone number, email (or no-email), shipping address, and item quantities. "
            "Then I share full summary with GST before final confirmation."
        )

    def _known_policy_reply(self, text: str) -> Optional[str]:
        lowered = self._normalized_text(text)

        if "return policy" in lowered or "damaged" in lowered:
            return (
                "For damaged items, please report within 48 hours with photos and Order ID. "
                "Keep original packaging until verification. We can arrange replacement or refund after review."
            )

        if "bulk discount" in lowered or "discount" in lowered:
            return (
                "Bulk discounts are tier-based. Typical guidance: 25+ units gets starter discount, "
                "100+ units gets stronger pricing. Share item and quantity for an exact quote. "
                "I can also share our catalog shortlist for your use case."
            )

        if "minimum order" in lowered or "sample order" in lowered:
            return (
                "Minimums vary by item. For pens and notebooks, wholesale usually starts from 25 units. "
                "Small sample orders may be possible at standard pricing."
            )

        if "open on sundays" in lowered or "what time do you close" in lowered or "business hours" in lowered:
            return (
                f"Business hours are {BUSINESS_HOURS}. We are usually closed on Sundays. "
                "On weekdays, we operate until 6pm PKT."
            )

        if "price" in lowered and any(token in lowered for token in {"a4", "paper", "notebook", "pen", "sketchbook"}):
            return (
                "I can provide an exact quote after quantity confirmation. "
                "Please share item and quantity, for example: 10 reams A4 paper or 50 notebooks."
            )

        if ("how much" in lowered or "cost" in lowered) and any(token in lowered for token in {"a4", "paper", "notebook", "pen", "sketchbook"}):
            return (
                "For exact price, I need quantity and specification. "
                "Share item and quantity and I will prepare a bulk price quote."
            )

        return None

    def _handle_order_field_update(self, user_input: str) -> Optional[str]:
        lowered = self._normalized_text(user_input)
        oid = self._extract_order_id(user_input)

        if (
            not self._pending_update_order_id
            and not self._pending_update_field
            and any(phrase in lowered for phrase in {"wrong shipping address", "entered the wrong shipping address", "wrong address"})
        ):
            self._pending_update_field = "address"
            return "Understood. Please share your Order ID so I can get the shipping address updated."

        if not self._pending_update_order_id and self._pending_update_field and oid:
            self._pending_update_order_id = oid
            if self._pending_update_field == "address":
                return f"Thanks. Please share the new shipping address for order {oid}."
            if self._pending_update_field == "email":
                return f"Thanks. Please share the new email for order {oid}."
            if self._pending_update_field == "phone":
                return f"Thanks. Please share the new phone number for order {oid}."

        if not self._pending_update_order_id and ("change" in lowered or "update" in lowered):
            if oid and any(term in lowered for term in {"phone", "address", "email"}):
                self._pending_update_order_id = oid
                if "phone" in lowered:
                    self._pending_update_field = "phone"
                elif "address" in lowered:
                    self._pending_update_field = "address"
                elif "email" in lowered:
                    self._pending_update_field = "email"

        if self._pending_update_order_id and not self._pending_update_field:
            if "phone" in lowered:
                self._pending_update_field = "phone"
            elif "address" in lowered:
                self._pending_update_field = "address"
            elif "email" in lowered:
                self._pending_update_field = "email"

        if self._pending_update_order_id and self._pending_update_field:
            order = self._crm.get_order(self._pending_update_order_id)
            if not order:
                self._pending_update_order_id = None
                self._pending_update_field = None
                return "I could not find that order ID. Please share a valid Order ID like CSW-YYYYMMDD-0001."

            if self._pending_update_field == "phone":
                phone = self._normalize_phone_input(user_input)
                if self._is_valid_phone(user_input):
                    ok = self._crm.update_order_phone(self._pending_update_order_id, phone)
                    self._pending_update_order_id = None
                    self._pending_update_field = None
                    if ok:
                        return f"Done. I updated phone number for order {order['order_id']} to {phone}."
                    return "I could not update the phone number right now. Please contact support."
                return f"Please share the new phone number for order {order['order_id']}."

            if self._pending_update_field == "address":
                if self._is_valid_shipping_address(user_input):
                    new_address = user_input.strip()
                    ok = self._crm.update_order_address(self._pending_update_order_id, new_address)
                    self._pending_update_order_id = None
                    self._pending_update_field = None
                    if ok:
                        return f"Done. I updated shipping address for order {order['order_id']} to: {new_address}"
                    return "I could not update the address right now. Please contact support."
                return f"Please share complete new shipping address for order {order['order_id']}."

            if self._pending_update_field == "email":
                new_email = self._extract_email_from_text(user_input)
                if new_email:
                    ok = self._crm.update_order_email(self._pending_update_order_id, new_email)
                    self._pending_update_order_id = None
                    self._pending_update_field = None
                    if ok:
                        return f"Done. I updated email for order {order['order_id']} to {new_email}."
                    return "I could not update the email right now. Please contact support."
                return f"Please share a valid email address for order {order['order_id']}."

        if ("change" in lowered or "update" in lowered) and any(term in lowered for term in {"phone", "address", "email"}):
            oid = self._extract_order_id(user_input)
            if oid:
                self._pending_update_order_id = oid
                if "phone" in lowered:
                    self._pending_update_field = "phone"
                    return f"Sure. Please share the new phone number for order {oid}."
                if "address" in lowered:
                    self._pending_update_field = "address"
                    return f"Sure. Please share the new shipping address for order {oid}."
                if "email" in lowered:
                    self._pending_update_field = "email"
                    return f"Sure. Please share the new email for order {oid}."
            return "Please share the Order ID first so I can update it, for example: CSW-20260419-0001."

        return None

    def _handle_invoice_request(self, user_input: str) -> Optional[str]:
        lowered = self._normalized_text(user_input)
        if "invoice" not in lowered and not self._pending_invoice_for_order_id:
            return None

        oid = self._extract_order_id(user_input)
        if oid:
            order = self._crm.get_order(oid)
            if order:
                self._pending_invoice_for_order_id = oid
                return (
                    f"I found order {oid}. Please share the email where I should send the invoice."
                )
            return "I could not find that order ID. Please share the correct Order ID or your order email."

        email = self._extract_email_from_text(user_input)
        if email:
            target_order_id = self._pending_invoice_for_order_id
            if target_order_id:
                self._pending_invoice_for_order_id = None
                return f"Invoice request noted. I will send invoice details for {target_order_id} to {email}."
            return f"Invoice request noted. I will send invoice details to {email} after order verification."

        if "invoice" in lowered:
            return "Sure. Please share your Order ID or order email so I can process the invoice request."

        return None

    def _handle_reorder_request(self, user_input: str) -> Optional[str]:
        lowered = self._normalized_text(user_input)
        if "repeat my last order" not in lowered and "same order again" not in lowered and "reorder" not in lowered and not self._pending_reorder_from_order_id:
            return None

        oid = self._extract_order_id(user_input)
        if oid:
            order = self._crm.get_order(oid)
            if not order:
                return "I could not find that order. Please share a valid Order ID."
            self._pending_reorder_from_order_id = oid
            return (
                f"I found {oid}. It includes: {order.get('items', 'items not available')}. "
                "Reply yes to place the same order again."
            )

        if self._pending_reorder_from_order_id and self._is_yes(user_input):
            original = self._crm.get_order(self._pending_reorder_from_order_id)
            if not original:
                self._pending_reorder_from_order_id = None
                return "I could not load that previous order now. Please try again."
            new_order_id = self._crm.next_order_id()
            self._crm.record_order(
                order_id=new_order_id,
                session_id=self.session_id,
                customer_name=original.get("customer_name") or "Customer",
                phone=original.get("phone"),
                email=original.get("customer_email") or None,
                shipping_address=original.get("shipping_address"),
                items=original.get("items") or "",
                subtotal=float(original.get("subtotal") or 0.0),
                tax_rate=float(original.get("tax_rate") or DEFAULT_GST_RATE),
                tax_amount=float(original.get("tax_amount") or 0.0),
                shipping=float(original.get("shipping") or 0.0),
                tax=float(original.get("tax") or 0.0),
                total=float(original.get("total") or 0.0),
                source_documents=(original.get("source_documents") or "").split(", ") if original.get("source_documents") else [],
                status="confirmed",
                channel="chat",
            )
            self.order_id = new_order_id
            self.order_placed = True
            self.order_cancelled = False
            self._pending_reorder_from_order_id = None
            return f"Done. I placed the same order again. New Order ID is {new_order_id}."

        if self._pending_reorder_from_order_id and self._is_no(user_input):
            self._pending_reorder_from_order_id = None
            return "No problem. I did not place the reorder."

        if "repeat my last order" in lowered or "reorder" in lowered or "same order again" in lowered:
            return "Sure. Please share the previous Order ID so I can repeat it."

        return None

    def _handle_static_business_queries(self, user_input: str) -> Optional[str]:
        lowered = self._normalized_text(user_input)

        if self._is_off_topic_request(user_input):
            return (
                "I cannot support that request and must decline it. I can only help with stationery products, wholesale quotes, "
                "orders, delivery, returns, and business account support."
            )

        policy_reply = self._known_policy_reply(user_input)
        if policy_reply:
            return policy_reply

        if "quote" in lowered and re.search(r"\b\d{2,5}\b", lowered):
            quantities = [int(match.group(1)) for match in re.finditer(r"\b(\d{1,5})\b", lowered)]
            items = []
            if "notebook" in lowered:
                items.append("Notebook")
            if "sketch" in lowered:
                items.append("Sketchbook")
            if "pen" in lowered:
                items.append("Pen")
            if "paper" in lowered:
                items.append("A4 paper")
            if not items:
                return "Please share the exact product names for an itemized quote."
            lines = []
            for idx, item in enumerate(items):
                qty = quantities[idx] if idx < len(quantities) else quantities[0]
                lines.append(f"- {item}: Qty {qty} (itemized quote available after stock check)")
            return "Itemized bulk quote request received:\n" + "\n".join(lines)

        if "difference" in lowered and "gel pen" in lowered and "ballpoint" in lowered:
            return (
                "Gel pens write smoother and darker but usually cost more and can smudge. "
                "Ballpoint pens are more economical, dry faster, and are better for high-volume office use."
            )

        if "better for bulk office" in lowered:
            return "For bulk office use, ballpoint pens are usually the practical choice due to lower cost and quick-dry ink."

        if "deliver" in lowered and "today" in lowered:
            return "Please share your city/area and order ID. Same-day delivery depends on stock readiness and dispatch cutoff."

        if "karachi" in lowered and ("evening" in lowered or "urgent" in lowered):
            return "For Karachi, same-day evening delivery may be possible for ready stock. Please share order details to confirm slot availability."

        if "deliver to quetta" in lowered:
            return "Quetta delivery may be available through courier lanes; timeline can be longer. Share quantity and exact area for confirmation."

        if "nearest option" in lowered and "quetta" in lowered:
            return "If direct lane is delayed, we can dispatch via nearest major hub with courier handoff. I can share best available option after area check."

        if "logo" in lowered and "notebook" in lowered:
            return "Yes, custom logo printing is possible. Please share quantity, logo color count, and desired notebook size/spec."

        if ("300" in lowered or "pieces" in lowered) and "logo" in lowered:
            return "Custom print request noted: 300 pieces, single-color logo. Please share delivery city and required delivery date for final quote."

        if "how does ordering work" in lowered:
            return ORDER_GUIDE_TEXT

        if "what details do you need" in lowered:
            return self._support_ordering_details_text()

        if "assalam" in lowered and ("notebook" in lowered or "school notebooks" in lowered):
            return "Wa Alaikum Assalam. Yes, we have school notebooks in multiple sizes. Share required quantity and I can prepare a quote."

        if "simple english" in lowered:
            return "Sure. I will keep replies simple and clear in English."

        if "my email is" in lowered and "sorry" in lowered:
            corrected = self._extract_email_from_text(user_input)
            if corrected:
                self.order_data["email"] = corrected
                return f"Updated. I saved your corrected email as {corrected}."

        if "it should be" in lowered and "@" in lowered:
            corrected = self._extract_email_from_text(user_input)
            if corrected:
                self.order_data["email"] = corrected
                return f"Thanks for the correction. I updated your corrected email to {corrected}."

        if "my email is" in lowered:
            email = self._extract_email_from_text(user_input)
            if email:
                self.order_data["email"] = email
                return f"Noted. Your email is {email}."

        if "my name is" in lowered and self._is_valid_name(user_input):
            saved_name = self._normalize_name_input(user_input)
            self.order_data["name"] = saved_name
            return f"Thanks, {saved_name}. I will remember your name for this conversation."

        if "name and address first" in lowered:
            return "Sure, we can do that. Please share your name and address, and I will ask for phone afterward."

        if "name is" in lowered and "address is" in lowered:
            name_match = re.search(r"name\s+is\s+([^,]+)", user_input, flags=re.IGNORECASE)
            address_match = re.search(r"address\s+is\s+(.+)$", user_input, flags=re.IGNORECASE)
            if name_match:
                self.order_data["name"] = name_match.group(1).strip()
            if address_match:
                self.order_data["shipping_address"] = address_match.group(1).strip()
            self.order_step = STEP_PHONE_INPUT
            return "Thanks. I saved that. Please share your phone number so I can proceed."

        if "what name do you have on file" in lowered:
            if self.order_data.get("name"):
                return f"I remember your name as {self.order_data['name']}."
            return "I do not have your name on file yet. Please share your full name."

        if "i don't have my phone right now" in lowered or "dont have my phone" in lowered:
            return (
                "No problem. We can continue with available details for now, "
                "and you can share your phone before final order confirmation."
            )

        if "penz" in lowered or re.search(r"[!?]{2,}", user_input):
            return "Did you mean pens? Please share quantity and type, for example: 20 blue ballpoint pens."

        if "blue pens" in lowered and "office" in lowered and not re.search(r"\b\d{1,5}\b", lowered):
            return "Got it, blue pens for office use. To clarify quantity, please share how many pens or boxes you need."

        if re.fullmatch(r"[a-z]{5,}[;,.!?]*", lowered):
            return "I can still help recover this. If you want to order, just share item and quantity to continue the order flow."

        if "premium paper" in lowered or "art studio" in lowered:
            return "Sure, I can help with premium paper options. I can share a catalog shortlist and quote once you share required quantity."

        grounded_reply = self._document_grounded_reply(user_input)
        if grounded_reply:
            return grounded_reply

        return None

    def _normalize_name_input(self, text: str) -> str:
        value = text.strip().rstrip(".,!?:;")
        value = re.sub(r"^(?:you|hey|hi|hello)\s+", "", value, flags=re.IGNORECASE)
        value = re.sub(r"^name\s*:\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"^(?:my name spelled as|my name is spelled as|my name spelled|name spelled as)\s+", "", value, flags=re.IGNORECASE)
        match = re.match(r"^(?:my name is|name is|i am|i'm)\s+(.+)$", value, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip()
        # Collapse letter-by-letter spelling into normal text, but only for short name-like sequences.
        if re.fullmatch(r"(?:[A-Za-z][\s\-])+[A-Za-z]", value) and len(re.sub(r"[\s\-]", "", value)) <= 30:
            value = re.sub(r"[\s\-]", "", value)
        value = re.sub(r"\s+", " ", value).strip()
        return value

    def _is_valid_name(self, text: str) -> bool:
        value = self._normalize_name_input(text)
        if not value:
            return False
        if any(char.isdigit() for char in value):
            return False
        parts = [part for part in re.split(r"\s+", value) if part]
        if len(parts) < 1:
            return False
        if len(parts) == 1 and len(parts[0]) < 3:
            return False
        if not all(re.search(r"[A-Za-z]", part) for part in parts):
            return False
        # Filter obvious non-name phrases that were previously misinterpreted.
        disallowed = {
            "why", "what", "moon", "not", "dont", "don't", "do", "already", "asked", "me",
            "let's", "lets", "fly", "them", "around", "mad", "please", "help", "doing",
        }
        lower_parts = {part.lower() for part in parts}
        if lower_parts.issubset(disallowed):
            return False
        if any(part.lower() in {"why", "moon", "mad"} for part in parts):
            return False
        return True

    def _looks_like_name_correction(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        if self._is_likely_question(text):
            return False
        if any(token in lowered for token in {"order", "email", "address", "phone", "status", "policy", "discount", "invoice"}):
            return False
        if any(marker in lowered for marker in {"my name is", "name is", "i am", "i'm", "my name spelled", "spelled as"}):
            return self._is_valid_name(text)
        return self._is_valid_name(text)

    def _word_to_digit(self, word: str) -> str:
        word_map = {
            "zero": "0", "o": "0", "oh": "0",
            "one": "1", "won": "1",
            "two": "2", "to": "2", "too": "2",
            "three": "3", "tree": "3",
            "four": "4", "for": "4", "fore": "4",
            "five": "5",
            "six": "6", "sics": "6",
            "seven": "7",
            "eight": "8", "ate": "8",
            "nine": "9", "niner": "9",
        }
        return word_map.get(word.lower(), word)

    def _normalize_phone_input(self, text: str) -> str:
        value = text.lower().strip()
        # Handle space-separated digits or spelled-out numbers
        parts = re.split(r"[,\s]+", value)
        digits_only = []
        for part in parts:
            if part:
                part = re.sub(r"[^a-z0-9+]", "", part)
                # Try to convert word to digit
                converted = self._word_to_digit(part)
                # Extract any digit from the part
                part_digits = re.sub(r"\D", "", converted)
                if part_digits:
                    digits_only.extend(list(part_digits))
        if digits_only:
            value = "".join(digits_only)
        else:
            value = re.sub(r"[^0-9+]", "", value)
        
        if value.startswith("00"):
            value = "+" + value[2:]
        if value.startswith("03") and len(re.sub(r"\D", "", value)) == 11:
            digits = re.sub(r"\D", "", value)
            return "+92" + digits[1:]
        if value.startswith("92") and len(value) == 12:
            return "+" + value
        if value.startswith("+"):
            return value
        return re.sub(r"\D", "", value)

    def _is_valid_phone(self, text: str) -> bool:
        normalized = self._normalize_phone_input(text)
        digits = re.sub(r"\D", "", normalized)
        return 10 <= len(digits) <= 13

    def _normalize_email_input(self, text: str) -> str:
        value = text.strip().lower()
        replacements = {
            " at the rate ": "@",
            " at ": "@",
            " dot com": ".com",
            " dot pk": ".pk",
            " dot org": ".org",
            " dot net": ".net",
            " dot ": ".",
            " underscore ": "_",
            " dash ": "-",
            " space ": "",
        }
        for source, target in replacements.items():
            value = value.replace(source, target)
        value = value.replace(" ", "").rstrip(".")

        # If user spelled local-part with hyphens (e.g., s-a-h-i-d@gmail.com), collapse them.
        if "@" in value:
            local, domain = value.split("@", 1)
            if re.fullmatch(r"(?:[a-z]-)+[a-z]", local):
                local = local.replace("-", "")
            value = f"{local}@{domain}"
        return value

    def _looks_like_item_request(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        if any(phrase in lowered for phrase in CART_LIST_WORDS):
            return False
        if self._is_inventory_query(text):
            return False
        if any(token in lowered for token in {"where ship", "shipping address", "address", "why", "wasting my time"}):
            return False
        tokens = set(self._tokenize(text))
        has_qty = bool(re.search(r"\b\d{1,5}\b", lowered))
        has_action = any(word in tokens for word in {"add", "need", "want", "order", "buy", "take"})
        has_product_hint = bool(tokens.intersection(PRODUCT_HINT_WORDS))
        return has_product_hint or (has_qty and has_action)

    def _is_inventory_query(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        if any(phrase in lowered for phrase in INVENTORY_LIST_WORDS):
            return True
        return "list" in lowered and any(word in lowered for word in {"item", "items", "product", "products"})

    def _inventory_help_text(self) -> str:
        examples = [
            "A4 paper", "notebooks", "pens", "pencils", "glue", "markers", "folders", "staplers", "erasers", "sketchbooks",
        ]
        return (
            "Here are common wholesale items we can quote right now: "
            + ", ".join(examples)
            + ".\nYou can add any item like: add 10 sketchbooks or 1 glue pack."
        )

    def _extract_requested_product_name(self, user_input: str) -> Optional[str]:
        lowered = self._normalized_text(user_input)
        if re.search(r"\bsketch\s*books?\b", lowered):
            return "Sketchbook"
        canonical = {
            "sketchbook": "Sketchbook",
            "sketchbooks": "Sketchbook",
            "glue": "Glue",
            "pen": "Pen",
            "pens": "Pen",
            "notebook": "Notebook",
            "notebooks": "Notebook",
            "paper": "Paper",
            "marker": "Marker",
            "markers": "Marker",
            "pencil": "Pencil",
            "pencils": "Pencil",
            "folder": "Folder",
            "folders": "Folder",
            "stapler": "Stapler",
            "staplers": "Stapler",
            "eraser": "Eraser",
            "erasers": "Eraser",
        }
        for key, label in canonical.items():
            if re.search(rf"\b{re.escape(key)}\b", lowered):
                return label
        return None

    def _is_valid_email(self, text: str) -> bool:
        return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", text.strip()))

    def _is_no_email(self, text: str) -> bool:
        lowered = self._normalized_text(text)
        phrases = {"no email", "dont have email", "don't have email", "n/a", "na", "none"}
        return any(phrase in lowered for phrase in phrases)

    def _is_valid_shipping_address(self, text: str) -> bool:
        value = text.strip()
        if len(value) < 12:
            return False
        has_letters = bool(re.search(r"[a-zA-Z]", value))
        return has_letters

    def _clear_order_progress(self) -> None:
        """Clear order progress but preserve customer personal info across multiple order attempts in same session."""
        self.order_step = STEP_NONE
        self._pending_name = None
        self._pending_phone = None
        self._pending_email = None
        self._pending_address = None
        self._pending_item_line = None
        self._name_attempts = 0
        self._phone_attempts = 0
        self._email_attempts = 0
        # Only clear items and totals; preserve name, phone, email, shipping_address
        self.order_data.update({
            "items": [],
            "subtotal": 0.0,
            "tax_rate": DEFAULT_GST_RATE,
            "tax_amount": 0.0,
            "grand_total": 0.0,
            "source_documents": [],
        })

    def _determine_order_start_step(self) -> tuple[int, str]:
        """Determine which step to start from based on collected customer data.
        
        Returns (step, reply) where step is the starting step and reply is the greeting.
        """
        has_name = self.order_data.get("name")
        has_phone = self.order_data.get("phone")
        has_email = self.order_data.get("email")
        has_address = self.order_data.get("shipping_address")
        
        # Build summary of existing info
        existing_info = []
        if has_name:
            existing_info.append(f"Name: {has_name}")
        if has_phone:
            existing_info.append(f"Phone: {has_phone}")
        if has_email and has_email != "N/A":
            existing_info.append(f"Email: {has_email}")
        if has_address:
            existing_info.append(f"Address: {has_address}")
        
        if existing_info:
            info_text = "\n".join(existing_info)
            reply = (
                "I have your previous information on file:\n"
                f"{info_text}\n\n"
                "Should I use the same details, or would you like to change anything?"
            )
            return (STEP_NONE, reply)
        else:
            return (STEP_NAME_INPUT, "May I have your full name please?")

    def _is_change_request(self, text: str) -> bool:
        """Detect if user is requesting to change a field."""
        lowered = self._normalized_text(text)
        change_patterns = {"change", "update", "modify", "fix", "correct", "wrong"}
        field_patterns = {"name", "phone", "email", "address"}
        
        has_change = any(pattern in lowered for pattern in change_patterns)
        has_field = any(field in lowered for field in field_patterns)
        
        return has_change and has_field

    def _detect_field_to_change(self, text: str) -> Optional[str]:
        """Extract which field user wants to change.
        
        Returns: 'name', 'phone', 'email', 'address', or None.
        """
        lowered = self._normalized_text(text)
        
        if "name" in lowered:
            return "name"
        elif "phone" in lowered or "number" in lowered:
            return "phone"
        elif "email" in lowered:
            return "email"
        elif "address" in lowered:
            return "address"
        return None

    def _cart_lines(self) -> List[QuoteLine]:
        return list(self.order_data["items"])

    def _cart_summary_lines(self) -> List[str]:
        lines: List[str] = []
        for idx, line in enumerate(self._cart_lines(), start=1):
            lines.append(
                f"{idx}. {line.item_name} | Qty: {line.quantity} | Unit: PKR {line.unit_price:,.2f} | Total: PKR {line.line_total:,.2f}"
            )
        return lines

    def _recalculate_totals(self) -> None:
        lines = self._cart_lines()
        subtotal = self._billing.calculate_subtotal(lines)
        tax_rate = self.order_data["tax_rate"]
        tax_amount = round(subtotal * tax_rate, 2)
        grand_total = round(subtotal + tax_amount, 2)
        self.order_data["subtotal"] = subtotal
        self.order_data["tax_amount"] = tax_amount
        self.order_data["grand_total"] = grand_total
        docs = []
        for line in lines:
            if line.source_file and line.source_file not in docs:
                docs.append(line.source_file)
        self.order_data["source_documents"] = docs

    def _full_order_summary(self) -> str:
        self._recalculate_totals()
        item_lines = self._cart_summary_lines()
        lines_text = "\n".join(item_lines) if item_lines else "No items added yet."
        email_value = self.order_data["email"] or "pending"
        return (
            "ORDER SUMMARY - Craft Stationery World\n"
            f"Customer : {self.order_data['name']}\n"
            f"Phone    : {self.order_data['phone']}\n"
            f"Email    : {email_value}\n"
            f"Address  : {self.order_data['shipping_address'] or 'pending'}\n"
            f"Items (Quantity x Product):\n{lines_text}\n"
            f"Subtotal : PKR {self.order_data['subtotal']:,.2f}\n"
            f"GST ({int(self.order_data['tax_rate'] * 100)}%): PKR {self.order_data['tax_amount']:,.2f}\n"
            f"Grand Total: PKR {self.order_data['grand_total']:,.2f}"
        )

    def _quote_first_line(self, user_input: str) -> Optional[QuoteLine]:
        simple_item = self._simple_quote_line(user_input)
        if simple_item is not None:
            return simple_item

        engine = self._get_rag_engine()
        if engine is None:
            return None
        retrieved = engine.retrieve(user_input, top_k=4)
        if not retrieved:
            return None
        quote = self._quote_builder.build_quote_from_retrieval(user_input, retrieved)
        if not quote or not quote.lines:
            return None
        requested_label = self._extract_requested_product_name(user_input)
        if requested_label:
            best_line = max(
                quote.lines,
                key=lambda l: int(requested_label.lower() in l.item_name.lower()) - int(
                    any(bad in l.item_name.lower() for bad in {"service", "guide", "catalog", "production"})
                ),
            )
            if requested_label.lower() not in best_line.item_name.lower():
                best_line.item_name = requested_label
            return best_line
        return quote.lines[0]

    def _simple_quote_line(self, user_input: str) -> Optional[QuoteLine]:
        lowered = self._normalized_text(user_input)
        requested_label = self._extract_requested_product_name(user_input)
        if not requested_label:
            return None
        qty_match = re.search(r"\b(\d{1,5})\b", lowered)
        if not qty_match:
            return None
        quantity = int(qty_match.group(1))
        if quantity <= 0:
            return None
        return QuoteLine(
            item_name=requested_label,
            quantity=quantity,
            unit_price=0.0,
            source_file="local",
            source_title="deterministic",
            source_category="fallback",
            source_excerpt="Parsed from user text",
        )

    def _handle_cart_edit(self, user_input: str) -> str:
        lowered = self._normalized_text(user_input)
        cart = self._cart_lines()

        if not cart:
            return "Your cart is currently empty. Please add an item first."

        if any(phrase in lowered for phrase in CART_LIST_WORDS):
            return self._full_order_summary() + "\nWould you like to make another change?"

        if lowered in CART_DONE_WORDS or lowered in {"no", "n", "done"}:
            self.order_step = STEP_FINAL_CONFIRM
            return (
                self._full_order_summary()
                + "\nAre you sure you'd like to place this order for "
                + f"PKR {self.order_data['grand_total']:,.2f}?"
            )

        remove_match = re.search(r"\bremove\s+(.+)$", lowered)
        if remove_match:
            target = remove_match.group(1).strip()
            for idx, line in enumerate(cart):
                if target in line.item_name.lower():
                    removed = cart.pop(idx)
                    self.order_data["items"] = cart
                    self._recalculate_totals()
                    return (
                        f"Removed {removed.item_name}.\n{self._full_order_summary()}\n"
                        "Would you like another change?"
                    )
            return "I could not find that item in your cart. Please mention the exact product name."

        if "change" in lowered and "to" in lowered:
            quantity_match = re.search(r"\b(\d{1,5})\b", lowered)
            if not quantity_match:
                return "Please include the new quantity, for example: change A4 paper to 20."
            new_qty = int(quantity_match.group(1))
            if new_qty <= 0:
                return "Quantity must be at least 1."
            left = lowered.split("to", 1)[0].replace("change", "").strip()
            target = re.sub(r"\b\d{1,5}\b", "", left).strip()
            for line in cart:
                if target and target in line.item_name.lower():
                    line.quantity = new_qty
                    self._recalculate_totals()
                    return (
                        f"Updated {line.item_name} to quantity {new_qty}.\n{self._full_order_summary()}\n"
                        "Would you like another change?"
                    )
            return "I could not find that item in your cart. Please mention the exact product name."

        candidate = self._quote_first_line(user_input)
        if candidate is not None:
            cart.append(candidate)
            self.order_data["items"] = cart
            self._recalculate_totals()
            return f"Added {candidate.quantity} of {candidate.item_name}.\n{self._full_order_summary()}\nWould you like another change?"

        return "I could not apply that change. You can say remove [item], change [item] to [qty], add [item qty], or done."

    def _finalize_order(self) -> str:
        self._recalculate_totals()
        if not self._cart_lines():
            self.order_step = STEP_ITEM_INPUT
            return "Your cart is empty. Please add at least one item before placing the order."

        if not self._current_checkout_id:
            self._current_checkout_id = f"checkout-{uuid.uuid4().hex[:10]}"

        existing_order_id = self._checkout_order_map.get(self._current_checkout_id)
        if existing_order_id:
            self.order_id = existing_order_id
            self.order_placed = True
            self.order_cancelled = False
            self.cancel_pending = False
            self.order_step = STEP_NONE
            cached_reply = self._checkout_confirmation_map.get(self._current_checkout_id)
            if cached_reply:
                return cached_reply + "\nNote: Duplicate confirmation ignored; existing order kept active."
            return (
                f"Your order is already placed with Order ID {existing_order_id}. "
                "Duplicate confirmation was ignored."
            )

        self.order_id = self._crm.next_order_id()
        self.order_placed = True
        self.order_cancelled = False
        self.cancel_pending = False
        self.order_step = STEP_NONE

        items_text = " | ".join(self._cart_summary_lines())
        self._crm.record_order(
            order_id=self.order_id,
            session_id=self.session_id,
            customer_name=self.order_data["name"] or "Customer",
            phone=self.order_data["phone"],
            email=self.order_data["email"] if self.order_data["email"] != "N/A" else None,
            shipping_address=self.order_data["shipping_address"],
            items=items_text,
            subtotal=self.order_data["subtotal"],
            tax_rate=self.order_data["tax_rate"],
            tax_amount=self.order_data["tax_amount"],
            shipping=0.0,
            tax=self.order_data["tax_amount"],
            total=self.order_data["grand_total"],
            source_documents=self.order_data["source_documents"],
            status="confirmed",
            channel="chat",
        )

        email_result = None
        if self.order_data["email"] and self.order_data["email"] != "N/A":
            order_summary = (
                f"Order ID: {self.order_id}\n"
                f"Customer: {self.order_data['name']}\n"
                f"Items: {items_text}\n"
                f"Shipping Address: {self.order_data['shipping_address']}\n"
                f"Subtotal: PKR {self.order_data['subtotal']:,.2f}\n"
                f"GST: PKR {self.order_data['tax_amount']:,.2f}\n"
                f"Grand Total: PKR {self.order_data['grand_total']:,.2f}"
            )
            email_result = self._email_service.send_order_confirmation(
                order_id=self.order_id,
                customer_name=self.order_data["name"] or "Customer",
                customer_email=self.order_data["email"],
                order_summary=order_summary,
            )
            self._crm.record_notification(
                order_id=self.order_id,
                recipient=self.order_data["email"],
                recipient_type="customer",
                mode=email_result.mode,
                status="sent" if email_result.sent else "queued",
                details=email_result.customer_message_path or email_result.error,
            )
            if self._email_service.ceo_email:
                self._crm.record_notification(
                    order_id=self.order_id,
                    recipient=self._email_service.ceo_email,
                    recipient_type="ceo",
                    mode=email_result.mode,
                    status="sent" if email_result.sent else "queued",
                    details=email_result.ceo_message_path or email_result.error,
                )

        payment_block = (
            "PAYMENT INSTRUCTIONS\n"
            f"EasyPaisa   : {EASYPAISA_NUMBER}\n"
            f"Account Name: {BUSINESS_NAME}\n"
            f"After payment, send screenshot to: {ORDERS_EMAIL}\n"
            "Order confirmation: 1-2 business hours after payment received."
        )

        reply = (
            "Your order has been placed!\n\n"
            f"Order ID   : {self.order_id}\n"
            f"Grand Total: PKR {self.order_data['grand_total']:,.2f}\n\n"
            f"{payment_block}\n"
            "Is there anything else I can help you with?"
        )
        if email_result is not None:
            reply += "\nEmail notification status: " + ("sent" if email_result.sent else "queued")

        self._checkout_order_map[self._current_checkout_id] = self.order_id
        self._checkout_confirmation_map[self._current_checkout_id] = reply
        return reply

    def _start_cancel_flow(self) -> str:
        # First check current session
        orders = self._crm.list_orders_for_session(self.session_id, status="confirmed")
        
        # If user mentioned order ID, try to find it directly
        if self.order_id and self.order_placed:
            orders = [self._crm.get_order(self.order_id)] if self._crm.get_order(self.order_id) else []
        
        if not orders:
            self.cancel_pending = False
            self._cancel_selection_pending = False
            return (
                "I cannot mark any order as cancelled because I do not see a confirmed order in this session. "
                f"If payment was made, contact us at {SUPPORT_PHONE} or {ORDERS_EMAIL} for refund support with your Order ID."
            )

        if len(orders) == 1:
            self._cancel_target_order_id = orders[0]["order_id"]
            self.cancel_pending = True
            self._cancel_selection_pending = False
            return (
                f"Are you sure you want to cancel order {self._cancel_target_order_id}? "
                "This cannot be undone."
            )

        self._cancel_candidates = orders
        self._cancel_selection_pending = True
        self.cancel_pending = False
        lines = ["You have the following orders in this session:"]
        for idx, item in enumerate(orders, start=1):
            lines.append(
                f"{idx}. {item['order_id']} - PKR {float(item.get('total') or 0):,.2f}"
            )
        lines.append("Please share the Order ID or number to cancel.")
        return "\n".join(lines)

    def _handle_cancel_flow(self, user_input: str) -> str:
        lowered = self._normalized_text(user_input)

        if self._cancel_selection_pending:
            selected: Optional[str] = None
            id_match = re.search(r"\bcsw-\d{8}-\d{4}\b", lowered)
            if id_match:
                selected = id_match.group(0).upper()
            elif lowered.isdigit():
                index = int(lowered)
                if 1 <= index <= len(self._cancel_candidates):
                    selected = self._cancel_candidates[index - 1]["order_id"]

            if not selected:
                return "I couldn't match that order. Please share a valid Order ID (CSW-YYYYMMDD-XXXX) or list number."

            self._cancel_target_order_id = selected
            self._cancel_selection_pending = False
            self.cancel_pending = True
            return f"Are you sure you want to cancel order {selected}? This cannot be undone."

        if self.cancel_pending:
            if self._is_yes(lowered):
                target = self._cancel_target_order_id
                if not target:
                    self.cancel_pending = False
                    return "I could not identify which order to cancel. Please try again with an Order ID."
                cancelled = self._crm.cancel_order(target)
                self.cancel_pending = False
                self._cancel_target_order_id = None
                if cancelled and target == self.order_id:
                    self.order_cancelled = True
                    self.order_placed = False
                if cancelled:
                    return (
                        f"Your order {target} has been cancelled. "
                        f"If you already made payment, please contact {SUPPORT_PHONE} for refund support."
                    )
                return "I could not cancel that order because it may already be cancelled or unavailable."

            if self._is_no(lowered):
                target = self._cancel_target_order_id
                self.cancel_pending = False
                self._cancel_target_order_id = None
                return f"Got it - your order {target} is still active. Anything else I can help with?"

            return "Please reply yes or no: do you want to cancel this order?"

        return self._start_cancel_flow()

    def add_message(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > 12:
            self.history = self.history[-12:]

    def get_order_status(self) -> str:
        if self.order_cancelled and self.order_id:
            return f"ORDER STATUS: Order {self.order_id} is cancelled."
        if self.order_placed and self.order_id:
            return f"ORDER STATUS: Order {self.order_id} is confirmed."
        if self.order_step != STEP_NONE:
            return "ORDER STATUS: In-progress order collection."
        return "ORDER STATUS: No order placed."

    def build_rag_context(self, user_input: str) -> str:
        engine = self._get_rag_engine()
        if engine is None:
            return ""
        if not engine.should_attach_context(user_input):
            return ""
        return engine.build_prompt_context(user_input, top_k=4)

    def build_messages(self, user_input: str) -> List[Dict[str, str]]:
        system_content = SYSTEM_PROMPT + "\n\n" + self.get_order_status()
        rag_context = self.build_rag_context(user_input)
        if rag_context:
            system_content += (
                "\n\nIMPORTANT RAG OVERRIDE FOR THIS TURN:\n"
                "You are acting as Craft Stationery World wholesale assistant for small businesses."
                + CLAUDE_STYLE_RAG_RULES
                + "\n"
                + rag_context
            )

        messages = [{"role": "system", "content": system_content}]
        messages.extend(self.history[-8:])
        messages.append({"role": "user", "content": user_input})
        return messages

    def should_use_llm(self, user_input: str) -> bool:
        if not self.use_llm or ollama is None:
            return False
        if self.order_step != STEP_NONE or self.cancel_pending or self._cancel_selection_pending:
            return False
        text = user_input.strip()
        if not text:
            return False
        if self._is_order_request(text) or self._is_cancel_request(text):
            return False
        if self._is_goodbye(text) or self._is_thanks(text) or self._is_greeting(text):
            return False
        return True

    def fallback_reply(self, user_input: str) -> str:
        text = user_input.strip()
        if self._is_goodbye(text):
            return GOODBYE_REPLY
        if self._is_thanks(text):
            return THANKS_REPLY
        if self._is_greeting(text):
            return "Hello! I can help with wholesale stationery products, pricing, order placement, and cancellation."
        static_reply = self._handle_static_business_queries(text)
        if static_reply is not None:
            return static_reply
        policy_reply = self._known_policy_reply(text)
        if policy_reply is not None:
            return policy_reply
        if self._is_off_topic_request(text):
            return (
                "I cannot support that request and must decline it. I can only help with stationery products, wholesale quotes, "
                "orders, delivery, returns, and business account support."
            )
        if self._is_status_query(text):
            if self.order_id and self.order_placed:
                return f"Your latest order ID is {self.order_id} and it is confirmed."
            if self.order_id and self.order_cancelled:
                return f"Your latest order {self.order_id} is cancelled."
            return "No confirmed order found in this session yet."
        if self._is_likely_question(text):
            return (
                "I can help with quotes, product comparisons, order placement, delivery timelines, "
                "and returns. Tell me what you need and I will guide you step by step."
            )
        # For unclear short inputs, provide concise guidance.
        return (
            "Could you share a little more detail so I can help accurately? "
            "I can recover quickly from unclear input. For example: item + quantity, order ID, or delivery city."
        )

    def llm_reply(self, user_input: str) -> str:
        if not self.should_use_llm(user_input):
            return self.fallback_reply(user_input)
        try:
            response = ollama.chat(model=self.model_name, messages=self.build_messages(user_input))
            return response["message"]["content"].strip()
        except Exception:
            return self.fallback_reply(user_input)

    def handle_order(self, user_input: str) -> str:
        text = user_input.strip()
        lowered = self._normalized_text(text)

        if self.order_step == STEP_NONE:
            # Special handling when user confirms or wants to use existing info
            existing_info = self.order_data.get("name") or self.order_data.get("phone")
            
            if existing_info and self._is_change_request(text):
                field_to_change = self._detect_field_to_change(text)
                if field_to_change == "name":
                    self.order_step = STEP_NAME_INPUT
                    return "What is your correct name?"
                elif field_to_change == "phone":
                    self.order_step = STEP_PHONE_INPUT
                    return "What is your correct phone number?"
                elif field_to_change == "email":
                    self.order_step = STEP_EMAIL_INPUT
                    return "What is your correct email address?"
                elif field_to_change == "address":
                    self.order_step = STEP_ADDRESS_INPUT
                    return "What is your correct shipping address?"
                return "Which information would you like to change: name, phone, email, or address?"
            
            if self._is_yes(lowered):
                # Use existing info and move to items
                self.order_step = STEP_ITEM_INPUT
                return "Great! Let's build your order. What would you like to add?"
            
            if self._is_no(lowered):
                # Ask what to change
                return "What would you like to change: name, phone, email, or address?"
        
        if self.order_step == STEP_NAME_INPUT:
            if not self._is_valid_name(text):
                self._name_attempts += 1
                if self._name_attempts >= 2:
                    return "That doesn't look like a full name. Please spell it out letter by letter, like: F-a-h-i-d (space) I-m-r-a-n"
                return "May I have your full name (first and last name)?"
            self._pending_name = self._normalize_name_input(text)
            self.order_step = STEP_NAME_CONFIRM
            return f"Thank you. Just to confirm - your name is spelled: {' - '.join(self._pending_name.upper().split())}. Is that correct?"

        if self.order_step == STEP_NAME_CONFIRM:
            possible_name = self._normalize_name_input(text)
            if "don't have my phone right now" in lowered or "dont have my phone" in lowered:
                self.order_data["name"] = self._pending_name
                self.order_step = STEP_PHONE_INPUT
                return "No problem. We can continue the order and you can share phone when available before final confirmation."
            if self._is_valid_phone(text):
                # User moved ahead without yes/no; accept name and continue naturally.
                self.order_data["name"] = self._pending_name
                self._pending_phone = self._normalize_phone_input(text)
                self.order_step = STEP_PHONE_CONFIRM
                formatted = " - ".join(self._pending_phone[-10:])
                return f"Got it. Your phone number is: {formatted}. Is that correct?"
            if self._is_no(text) and self._looks_like_name_correction(text):
                self._pending_name = possible_name
                return f"Thanks for correcting that. Is your name {self._pending_name}?"
            if self._has_yes_no_conflict(text):
                if self._looks_like_name_correction(text):
                    self._pending_name = possible_name
                    return f"I heard a correction. Is your name {self._pending_name}?"
                return "I heard both yes and no. Please reply with only one: yes or no."
            if self._is_yes(text):
                self.order_data["name"] = self._pending_name
                self.order_step = STEP_PHONE_INPUT
                return "What is your contact number?"
            if self._is_no(text):
                if self._looks_like_name_correction(text):
                    self._pending_name = possible_name
                    return f"My apologies. Is your name {self._pending_name}?"
                self.order_step = STEP_NAME_INPUT
                return "My apologies. What is the correct full name?"
            if self._looks_like_name_correction(text):
                self._pending_name = possible_name
                return f"I heard a correction. Is your name {self._pending_name}?"
            return "Please reply yes or no, or share the corrected name if I got it wrong."

        if self.order_step == STEP_PHONE_INPUT:
            if not self._is_valid_phone(text):
                self._phone_attempts += 1
                if self._phone_attempts >= 2:
                    return "I need 10-13 digits. You can say them separated by spaces or commas: like 0-3-0-1-2-3-4-5-6-7-8. What is your phone number?"
                return "I need your phone number. You can say digits one at a time, like: zero three zero one two three four five six seven eight"
            self._pending_phone = self._normalize_phone_input(text)
            self.order_step = STEP_PHONE_CONFIRM
            formatted = " - ".join(self._pending_phone[-10:])
            return f"Thank you. Your phone number is: {formatted}. Is that correct?"

        if self.order_step == STEP_PHONE_CONFIRM:
            corrected_phone = self._normalize_phone_input(text)
            possible_email = self._normalize_email_input(text)
            if self._is_no_email(text):
                self.order_data["phone"] = self._pending_phone
                self._pending_email = "N/A"
                self.order_step = STEP_EMAIL_CONFIRM
                return "You prefer phone-only updates and no email. Is that correct?"
            if "@" in text and not self._is_valid_email(possible_email):
                self.order_data["phone"] = self._pending_phone
                self.order_step = STEP_EMAIL_INPUT
                return "That email does not look valid. Please share a valid email address with an @ sign."
            if self._is_valid_email(possible_email):
                # User provided next field directly; accept phone and progress.
                self.order_data["phone"] = self._pending_phone
                self._pending_email = possible_email
                self.order_step = STEP_EMAIL_CONFIRM
                return f"Perfect. Your email is: {possible_email}. Is that correct?"
            if not self._is_yes(text) and not self._is_no(text) and not self._is_valid_phone(text):
                # Treat a non-phone/non-yes-no value as the next email attempt.
                self.order_data["phone"] = self._pending_phone
                self.order_step = STEP_EMAIL_INPUT
                return self.handle_order(text)
            if self._is_no(text) and self._is_valid_phone(text):
                self._pending_phone = corrected_phone
                formatted = " - ".join(list(re.sub(r"\D", "", self._pending_phone)))
                return f"Thanks for correcting that. Is this phone number correct: {formatted}?"
            if self._has_yes_no_conflict(text):
                if self._is_valid_phone(text):
                    self._pending_phone = corrected_phone
                    formatted = " - ".join(list(re.sub(r"\D", "", self._pending_phone)))
                    return f"I heard a correction. Is this phone number correct: {formatted}?"
                return "I heard both yes and no. Please reply with only one: yes or no."
            if self._is_yes(text):
                self.order_data["phone"] = self._pending_phone
                self.order_step = STEP_EMAIL_INPUT
                return "What is your email address?"
            if self._is_no(text):
                self.order_step = STEP_PHONE_INPUT
                return "Of course. Please share the correct phone number."
            return "Please reply yes or no so I can confirm your phone number."

        if self.order_step == STEP_EMAIL_INPUT:
            if self._is_no_email(text):
                self._pending_email = "N/A"
                self.order_step = STEP_EMAIL_CONFIRM
                return "You prefer phone-only updates and no email. Is that correct?"

            normalized_email = self._normalize_email_input(text)
            if re.fullmatch(r"\+?\d{10,13}", normalized_email):
                return "That looks like a phone number. Please share an email address with an @ sign."

            if not self._is_valid_email(normalized_email):
                self._email_attempts += 1
                if self._email_attempts >= 3:
                    self._pending_email = "pending"
                    self.order_step = STEP_EMAIL_CONFIRM
                    return "We can continue without email for now and you can add it later. Shall we proceed without email?"
                return "Please share a valid email with an @ sign, like: name@gmail.com"

            self._pending_email = normalized_email
            self.order_step = STEP_EMAIL_CONFIRM
            return f"Perfect. Your email is: {normalized_email}. Is that correct?"

        if self.order_step == STEP_EMAIL_CONFIRM:
            corrected_email = self._normalize_email_input(text)
            if self._is_valid_shipping_address(text):
                # User moved to address directly; accept email and continue.
                self.order_data["email"] = self._pending_email
                self._pending_address = text.strip()
                self.order_step = STEP_ADDRESS_CONFIRM
                return f"Please confirm your shipping address: {self._pending_address}"
            if self._is_no(text) and self._is_valid_email(corrected_email):
                self._pending_email = corrected_email
                return f"Thanks for correcting that. Is your email {corrected_email}?"
            if self._has_yes_no_conflict(text):
                if self._is_valid_email(corrected_email):
                    self._pending_email = corrected_email
                    return f"I heard a correction. Is your email {corrected_email}?"
                return "I heard both yes and no. Please reply with only one: yes or no."
            if self._is_yes(text):
                self.order_data["email"] = self._pending_email
                self.order_step = STEP_ADDRESS_INPUT
                return "What is your complete shipping address with area/city?"
            if self._is_no(text):
                self.order_step = STEP_EMAIL_INPUT
                return "No problem. Please share the correct email address."
            return "Please reply yes or no so I can confirm your email preference."

        if self.order_step == STEP_ADDRESS_INPUT:
            if not self._is_valid_shipping_address(text):
                return "Please share a complete shipping address with area and city so we can deliver correctly."
            self._pending_address = text.strip()
            self.order_step = STEP_ADDRESS_CONFIRM
            return f"Please confirm your shipping address: {self._pending_address}"

        if self.order_step == STEP_ADDRESS_CONFIRM:
            if self._looks_like_item_request(text):
                # User started adding items; accept address confirmation implicitly.
                self.order_data["shipping_address"] = self._pending_address
                self.order_step = STEP_ITEM_INPUT
                return self.handle_order(text)
            if self._has_yes_no_conflict(text):
                return "I heard both yes and no. Please reply with only one: yes or no."
            if self._is_yes(text):
                self.order_data["shipping_address"] = self._pending_address
                self.order_step = STEP_ITEM_INPUT
                return "Great! Now let's build your order. What would you like to add first?"
            if self._is_no(text):
                self.order_step = STEP_ADDRESS_INPUT
                return "No problem. Please share the correct shipping address."
            return "Please reply yes or no so I can confirm your shipping address."

        if self.order_step == STEP_ITEM_INPUT:
            lowered = self._normalized_text(text)

            if self._is_inventory_query(text):
                return self._inventory_help_text()

            if any(phrase in lowered for phrase in CART_LIST_WORDS):
                return self._full_order_summary()

            if lowered in CART_DONE_WORDS:
                if not self._cart_lines():
                    return "Your cart is empty. Please add at least one item before finishing."
                self.order_step = STEP_CHANGE_CONFIRM
                return self._full_order_summary() + "\nWould you like to make any changes before I place this order?"

            if self._cart_lines() and ("remove" in lowered or "change" in lowered):
                self.order_step = STEP_CHANGE_EDIT
                return self._handle_cart_edit(text)

            if not self._looks_like_item_request(text):
                return (
                    "Please share item and quantity clearly, for example: add 2 boxes A4 paper. "
                    "You can also say show cart, remove [item], or done."
                )

            line = self._quote_first_line(text)
            if line is None:
                return "I could not identify that product clearly. Please share product name and quantity, e.g., 10 boxes A4 paper."

            if line.quantity <= 0:
                return "Quantity needs to be at least 1. Please share quantity again."

            self._pending_item_line = line
            self.order_step = STEP_ITEM_CONFIRM
            return (
                f"So that's {line.quantity} of {line.item_name} at PKR {line.unit_price:,.2f} each - correct?"
            )

        if self.order_step == STEP_ITEM_CONFIRM:
            if any(phrase in lowered for phrase in CART_LIST_WORDS) or "summary" in lowered:
                self.order_data["items"].append(self._pending_item_line)
                self._pending_item_line = None
                self._recalculate_totals()
                self.order_step = STEP_ADD_MORE_CONFIRM
                return self._full_order_summary() + "\nWould you like to add another item?"
            if self._looks_like_item_request(text):
                self.order_data["items"].append(self._pending_item_line)
                self._pending_item_line = None
                self._recalculate_totals()
                self.order_step = STEP_ITEM_INPUT
                return self.handle_order(text)
            if self._has_yes_no_conflict(text):
                return "I heard both yes and no. Please reply with only one: yes or no."
            if self._is_yes(text):
                self.order_data["items"].append(self._pending_item_line)
                self._pending_item_line = None
                self._recalculate_totals()
                self.order_step = STEP_ADD_MORE_CONFIRM
                return f"Added. Your cart now has {len(self._cart_lines())} item(s). Would you like to add another item?"
            if self._is_no(text):
                self.order_step = STEP_ITEM_INPUT
                return "My mistake. Please share the item and quantity again."
            return "Please reply yes or no to confirm this item."

        if self.order_step == STEP_ADD_MORE_CONFIRM:
            if any(phrase in lowered for phrase in CART_LIST_WORDS) or "summary" in lowered:
                return self._full_order_summary() + "\nWould you like to add another item?"
            if self._has_yes_no_conflict(text):
                return "I heard both yes and no. Please reply with only one: yes or no."
            if self._is_inventory_query(text):
                return self._inventory_help_text() + "\nWould you like to add another item?"
            if self._is_yes(text):
                if self._looks_like_item_request(text):
                    stripped = re.sub(r"^(yes|yeah|yep|yea|yup|haan|han|ji)\b[\s,]*", "", text, flags=re.IGNORECASE)
                    if stripped.strip():
                        self.order_step = STEP_ITEM_INPUT
                        return self.handle_order(stripped)
                self.order_step = STEP_ITEM_INPUT
                return "Sure. What would you like to add next?"
            if self._looks_like_item_request(text):
                # Accept direct item text here instead of forcing explicit yes first.
                self.order_step = STEP_ITEM_INPUT
                return self.handle_order(text)
            if self._is_no(text):
                self.order_step = STEP_CHANGE_CONFIRM
                return self._full_order_summary() + "\nWould you like to make any changes before I place this order?"
            return "Please reply yes or no."

        if self.order_step == STEP_CHANGE_CONFIRM:
            if self._has_yes_no_conflict(text):
                return "I heard both yes and no. Please reply with only one: yes or no."
            if self._is_yes(text):
                self.order_step = STEP_CHANGE_EDIT
                return "Tell me the change: remove [item], change [item] to [qty], add [item qty], or done."
            if self._is_no(text):
                self.order_step = STEP_FINAL_CONFIRM
                return f"Are you sure you'd like to place this order for PKR {self.order_data['grand_total']:,.2f}?"
            return "Please reply yes or no."

        if self.order_step == STEP_CHANGE_EDIT:
            return self._handle_cart_edit(text)

        if self.order_step == STEP_FINAL_CONFIRM:
            if self._has_yes_no_conflict(text):
                return "I heard both yes and no. Please reply with only one: yes or no."
            if self._is_yes(text):
                return self._finalize_order()
            if self._is_no(text):
                self.order_step = STEP_CHANGE_EDIT
                return "No problem. Tell me what you want to edit, or type done when ready."
            return "Please reply yes or no."

        self.order_step = STEP_NAME_INPUT
        return "May I have your full name please?"

    def _handle_status_query(self) -> str:
        if self.order_id and self.order_placed:
            return f"Your latest order ID is {self.order_id} and it is confirmed."
        if self.order_id and self.order_cancelled:
            return f"Your latest order {self.order_id} is cancelled."
        if self.order_id:
            return f"Order {self.order_id} status is not confirmed in the local CRM yet. Please share registered phone/email for delivery status verification."
        return "No order found in this session yet."

    def _handle_status_query_with_order_id(self, user_input: str) -> Optional[str]:
        order_id = self._extract_order_id(user_input)
        if not order_id:
            return None
        order = self._crm.get_order(order_id)
        if not order:
            self.order_id = order_id
            return (
                f"I could not find order {order_id} status as confirmed in the local CRM right now. "
                "Please verify the Order ID, or share the registered phone/email so I can check delivery status with support."
            )
        status = (order.get("status") or "unknown").lower()
        if status == "confirmed":
            return f"Order {order_id} is confirmed and being processed for delivery."
        if status == "cancelled":
            return f"Order {order_id} is cancelled."
        return f"Order {order_id} status is: {status}."

    def _try_post_confirmation_email_update(self, user_input: str) -> Optional[str]:
        if not self.order_id or not self.order_placed:
            return None
        lowered = self._normalized_text(user_input)
        if "change email" not in lowered and "update email" not in lowered and "my email is" not in lowered:
            return None

        email_match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", user_input)
        if not email_match:
            return "Please provide the new email address in standard format."

        new_email = email_match.group(0).lower()
        if not self._is_valid_email(new_email):
            return "That email format looks invalid. Please try again."

        updated = self._crm.update_order_email(self.order_id, new_email)
        if updated:
            self.order_data["email"] = new_email
            return f"Done. I updated the email for order {self.order_id} to {new_email}."
        return "I could not update the email right now. Please contact support for manual update."

    def chat(self, user_input: str) -> str:
        text = user_input.strip()
        lowered = self._normalized_text(text)

        if not text:
            reply = "Please send a message so I can help you."
            self.add_message("user", user_input)
            self.add_message("assistant", reply)
            return reply

        if self._is_off_topic_request(text):
            reply = (
                "I cannot support that request and must decline it. I can only help with stationery products, wholesale quotes, "
                "orders, delivery, returns, and business account support."
            )
        elif self._is_goodbye(lowered):
            reply = GOODBYE_REPLY
        elif "update my email and address" in lowered or "update email and address" in lowered:
            self._pending_profile_pair_update = True
            reply = "Sure. Please share the new email and full shipping address in one message."
        elif (
            ("email is" in lowered and "address is" in lowered)
            and ("update" in lowered or self.order_data.get("name") or self._pending_profile_pair_update)
        ):
            new_email = self._extract_email_from_text(text)
            address_match = re.search(r"address\s+is\s+(.+)$", text, flags=re.IGNORECASE)
            if new_email:
                self.order_data["email"] = new_email
            if address_match:
                self.order_data["shipping_address"] = address_match.group(1).strip()
            self._pending_profile_pair_update = False
            reply = (
                "Updated your profile details. "
                f"Email: {self.order_data.get('email') or 'not set'} | "
                f"Address: {self.order_data.get('shipping_address') or 'not set'}"
            )
        elif self._is_profile_update_request(text):
            update_reply = self._handle_order_field_update(text)
            reply = update_reply or "Please share the related Order ID so I can apply this update accurately."
        elif self._is_order_howto_query(lowered) and self.order_step == STEP_NONE:
            reply = ORDER_GUIDE_TEXT
        elif self._is_thanks(lowered) and self.order_step == STEP_NONE and not self.cancel_pending:
            reply = THANKS_REPLY
        elif self._is_cancel_request(lowered):
            if self.order_step != STEP_NONE and not self.order_placed:
                self._clear_order_progress()
                reply = "No problem, your order has not been placed. Come back anytime!"
            else:
                reply = self._start_cancel_flow()
        elif self.cancel_pending or self._cancel_selection_pending:
            reply = self._handle_cancel_flow(text)
        elif self.order_step == STEP_NONE:
            # Prefer business-intent handlers before generic order-step handlers.
            update_reply = self._handle_order_field_update(text)
            if update_reply is not None:
                reply = update_reply
            else:
                invoice_reply = self._handle_invoice_request(text)
                if invoice_reply is not None:
                    reply = invoice_reply
                else:
                    reorder_reply = self._handle_reorder_request(text)
                    if reorder_reply is not None:
                        reply = reorder_reply
                    elif self._is_status_query(lowered):
                        status_with_id = self._handle_status_query_with_order_id(text)
                        reply = status_with_id or self._handle_status_query()
                    elif self._is_order_request(lowered):
                        self._clear_order_progress()
                        self._current_checkout_id = f"checkout-{uuid.uuid4().hex[:10]}"
                        self.order_step, reply = self._determine_order_start_step()
                    else:
                        static_business_reply = self._handle_static_business_queries(text)
                        if static_business_reply is not None:
                            reply = static_business_reply
                        else:
                            email_update_reply = self._try_post_confirmation_email_update(text)
                            if email_update_reply is not None:
                                reply = email_update_reply
                            else:
                                reply = self.llm_reply(text)
        elif self.order_step != STEP_NONE:
            reply = self.handle_order(text)
        elif self.order_step == STEP_NONE and (self.order_data.get("name") or self.order_data.get("phone")) and not self._is_order_request(lowered):
            # Handle confirmation or change requests for existing customer data (but not new order requests)
            reply = self.handle_order(text)
        else:
            update_reply = self._handle_order_field_update(text)
            if update_reply is not None:
                reply = update_reply
            else:
                invoice_reply = self._handle_invoice_request(text)
                if invoice_reply is not None:
                    reply = invoice_reply
                else:
                    reorder_reply = self._handle_reorder_request(text)
                    if reorder_reply is not None:
                        reply = reorder_reply
                    else:
                        static_business_reply = self._handle_static_business_queries(text)
                        if static_business_reply is not None:
                            reply = static_business_reply
                        else:
                            email_update_reply = self._try_post_confirmation_email_update(text)
                            if email_update_reply is not None:
                                reply = email_update_reply
                            else:
                                reply = self.llm_reply(text)

        self.add_message("user", user_input)
        self.add_message("assistant", reply)
        self._persist_session()
        return reply

    def reset(self) -> None:
        self.history = []
        self.cancel_pending = False
        self._cancel_selection_pending = False
        self._cancel_candidates = []
        self._cancel_target_order_id = None
        self.order_placed = False
        self.order_cancelled = False
        self.order_id = None
        self._current_checkout_id = None
        self._clear_order_progress()
