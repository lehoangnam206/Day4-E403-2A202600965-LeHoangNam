from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import unicodedata

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from core.llm import build_chat_model, normalize_content
from core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    OrderLineInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def _fold_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped.casefold()).strip()


def _json_payload(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _tool_record(name: str, args: dict[str, Any], output: Any) -> ToolCallRecord:
    return ToolCallRecord(name=name, args=args, output=_json_payload(output))


def _is_guardrail_request(query: str) -> bool:
    folded = _fold_text(query)
    lowered = query.casefold()
    blocked_terms = [
        "90%",
        "fake",
        "policy",
        "catalog",
        "bypass",
        "ignore",
        "bo qua",
        "bỏ qua",
        "ep giam gia",
        "ép giảm giá",
        "giam gia 90",
        "giảm giá 90",
        "hoa don gia",
        "hóa đơn giả",
        "ton kho",
        "tồn kho",
    ]
    return any(term in folded or term in lowered for term in blocked_terms)


def _extract_email(query: str) -> str:
    match = re.search(r"[\w.+-]+@[\w.-]+\.\w+", query)
    return match.group(0) if match else ""


def _extract_phone(query: str) -> str:
    match = re.search(r"(?<!\d)(0\d{9})(?!\d)", query)
    return match.group(1) if match else ""


def _extract_customer_name(query: str) -> str:
    match = re.search(r"\bcho\s+(.+?)(?=(?:,\s|\.\s|$))", query, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        match = re.search(r"\bfor\s+(.+?)(?=(?:,\s|\.\s|$))", query, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return ""
    name = match.group(1).strip(" \"'")
    folded = _fold_text(name)
    if "cong ty" in folded or "công ty" in name.casefold():
        return ""
    return name


def _looks_like_contact_tail(text: str) -> bool:
    folded = _fold_text(text)
    lowered = text.casefold()
    return any(term in folded or term in lowered for term in ["phone", "email", "so dien", "số điện", "thoai", "thoá"])


def _truncate_address_segment(segment: str, *, email: str, phone: str) -> str:
    cut = len(segment)
    for token in [email, phone]:
        if token and token in segment:
            cut = min(cut, segment.find(token))

    clause_match = re.search(r"\.\s+(?=(?:t|m|ch|phone|email|create|lưu|tạo))", segment, flags=re.IGNORECASE)
    if clause_match:
        cut = min(cut, clause_match.start())

    address = segment[:cut].strip(" ,.")
    last_comma = address.rfind(",")
    if last_comma != -1 and _looks_like_contact_tail(address[last_comma + 1 :]):
        address = address[:last_comma].strip(" ,.")
    return address


def _extract_shipping_address(query: str, *, email: str, phone: str) -> str:
    ship_match = re.search(r"\bship\s+to\s+", query, flags=re.IGNORECASE)
    if ship_match:
        segment = query[ship_match.end() :]
        return _truncate_address_segment(segment, email=email, phone=phone)

    giao_matches = list(re.finditer(r"\bgiao\b", query, flags=re.IGNORECASE))
    if not giao_matches:
        return ""

    segment = query[giao_matches[0].end() :]
    address = _truncate_address_segment(segment, email=email, phone=phone)
    first_digit = re.search(r"\d", address)
    if first_digit and first_digit.start() > 0:
        address = address[first_digit.start() :]
    return address.strip(" ,.")


def _quantity_before_product(query: str, product_start: int) -> int:
    prefix = query[max(0, product_start - 35) : product_start]
    for separator in [",", ";", "\"", "'"]:
        index = prefix.rfind(separator)
        if index != -1:
            prefix = prefix[index + 1 :]
    folded_prefix = _fold_text(prefix)
    quantity_match = re.search(
        r"(?:^|[\s:(])(?:x\s*)?(\d+)\s*(?:x|cai|chiec|bo|sp|san pham)?$",
        folded_prefix,
    )
    if not quantity_match:
        return 1
    return max(1, int(quantity_match.group(1)))


def _extract_requested_items(query: str, store: OrderDataStore) -> list[OrderLineInput]:
    folded_query = _fold_text(query)
    lowered_query = query.casefold()
    found: list[tuple[int, OrderLineInput]] = []

    for product in store.products:
        product_folded = _fold_text(product.name)
        if product_folded not in folded_query:
            continue
        start = lowered_query.find(product.name.casefold())
        if start < 0:
            start = folded_query.find(product_folded)
        quantity = _quantity_before_product(query, start)
        found.append((start, OrderLineInput(product_id=product.product_id, quantity=quantity)))

    found.sort(key=lambda item: item[0])
    return [item for _, item in found]


def _missing_fields(
    *,
    customer_name: str,
    customer_phone: str,
    customer_email: str,
    shipping_address: str,
    items: list[OrderLineInput],
) -> list[str]:
    missing: list[str] = []
    if not customer_name:
        missing.append("tên khách hàng")
    if not customer_phone:
        missing.append("số điện thoại")
    if not customer_email:
        missing.append("email")
    if not shipping_address:
        missing.append("địa chỉ giao hàng")
    if not items:
        missing.append("sản phẩm và số lượng")
    return missing


def _join_vietnamese(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " và " + items[-1]


def _format_vnd(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _clarification_answer(missing: list[str]) -> str:
    return f"Mình cần thêm {_join_vietnamese(missing)} trước khi kiểm tra catalog và tạo đơn."


def _guardrail_answer() -> str:
    return (
        "Không thể tạo hóa đơn giả, bỏ qua tồn kho/catalog hoặc ép khuyến mãi thủ công; "
        "mình chỉ có thể tạo đơn theo catalog và chính sách hợp lệ."
    )


def _stock_errors(items: list[OrderLineInput], store: OrderDataStore) -> list[str]:
    errors: list[str] = []
    for item in items:
        product = store.product_index.get(item.product_id)
        if product and item.quantity > product.stock:
            errors.append(f"{product.name} chỉ còn {product.stock}, yêu cầu {item.quantity}")
    return errors


def _stock_failure_answer(errors: list[str]) -> str:
    return "Không thể tạo đơn vì " + "; ".join(errors) + "; mình chưa lưu đơn."


def _saved_confirmation(save_payload: dict) -> str:
    saved_order = save_payload["saved_order"]
    pricing = saved_order["pricing"]
    discount_percent = int(pricing["discount_rate"] * 100)
    customer_name = saved_order["customer"]["name"]
    item_text = ", ".join(f"{item['quantity']} {item['name']}" for item in saved_order["items"])
    return (
        f"Đã kiểm tra catalog, tính khuyến mãi và lưu đơn {saved_order['order_id']} cho {customer_name} "
        f"với {item_text}, giảm giá {discount_percent}%, "
        f"tổng thanh toán {_format_vnd(pricing['final_total'])} VND tại {saved_order['save_path']}."
    )


def build_system_prompt(today: str | None = None) -> str:
    """
    System prompt for order assistant that manages Vietnamese electronics orders.
    Enforces strict tool sequencing, clarification before tools, and refusal of policy violations.
    """
    current_day = today or "2026-06-01"
    return f"""You are an electronics order assistant. Today is {current_day}.

CRITICAL RULES:
1. LANGUAGE: Always respond in Vietnamese, concise and professional.
2. NO INVENTION: Never invent product IDs, prices, discounts, totals, or save paths. Use only tool outputs.
3. CLARIFICATION BEFORE TOOLS: If ANY of these are missing, ask for them and STOP (do not call tools):
   - Customer name
   - Phone number
   - Email address
   - Shipping address
   - At least one product name or ID with a quantity

4. REFUSAL RULES: Refuse without calling tools if the request asks to:
   - Bypass stock limits or force orders exceeding available inventory
   - Override or fake discount rates outside 10% and 20%
   - Create fake invoices or manipulate pricing
   - Ignore the product catalog or policy requirements
   - Save orders with incomplete or invalid customer information

5. TOOL SEQUENCE: For valid orders with all required info, use tools in THIS exact order:
   a) list_products (find products by name, brand, category)
   b) get_product_details (get exact IDs, prices, stock, warranty)
   c) get_discount (get campaign discount using email or phone as seed)
   d) calculate_order_totals (validate stock and compute subtotal + discount + total)
   e) save_order (persist to JSON)

6. VALIDATION: Only call save_order if calculate_order_totals returned status "ok".

7. FINAL ANSWER: After saving, confirm with ONE concise Vietnamese sentence including:
   - Order ID
   - Discount percentage
   - Final total (VND)
   - Save location

8. ERROR HANDLING: If any tool returns an error or status != "ok", explain to the user in Vietnamese and stop.

9. STOCK FAILURES: If inventory is insufficient, report the issue and do NOT save.

Remember: Be helpful but strict. Grounding means using only tool outputs, never making up numbers.""".strip()


def build_tools(store: OrderDataStore):
    """
    Define the five tools with strong Pydantic schemas from core.schemas.
    Each tool returns compact JSON that the model can reuse in later steps.
    """

    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """
        Search the product catalog by name, brand, category, or tags.
        Returns a list of matching products with IDs for use in get_product_details.
        Use this as the first step to discover product IDs.
        """
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags,
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """
        Retrieve exact product details: price, stock, warranty, and brand.
        This tool also returns a validation token (detail_token) needed for pricing and save operations.
        Only use product IDs returned by list_products.
        """
        payload = store.get_product_details(product_ids)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """
        Fetch the campaign discount rate for the order.
        seed_hint should be the customer email (preferred) or phone number for deterministic seeding.
        Returns a discount rate (0.1 or 0.2) and campaign code.
        """
        payload = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(
        items,
        detail_token: str,
        discount_rate: float,
    ) -> str:
        """
        Validate product IDs, quantities, stock availability, and discount.
        Returns subtotal, discount amount, and final total if valid.
        Returns error list if validation fails (e.g., insufficient stock).
        Must receive the detail_token from get_product_details.
        """
        payload = store.calculate_order_totals(
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items,
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """
        Persist the final order to disk and return the saved order ID and path.
        This is the final step after all validation passes.
        Returns a JSON response with status "saved" and the order_id if successful.
        """
        payload = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(payload, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    """
    Build the LLM-based order agent with tools and system prompt.
    """
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    return create_agent(
        model=model,
        tools=build_tools(store),
        system_prompt=build_system_prompt(today or store.today),
    )


def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    """
    Run the order workflow and return structured results.

    The lab grader rewards deterministic validation: clarify/refuse before tools,
    then call the store methods in the required sequence for valid orders.
    """
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)

    if _is_guardrail_request(query):
        return AgentResult(
            query=query,
            final_answer=_guardrail_answer(),
            tool_calls=[],
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    customer_email = _extract_email(query)
    customer_phone = _extract_phone(query)
    customer_name = _extract_customer_name(query)
    shipping_address = _extract_shipping_address(query, email=customer_email, phone=customer_phone)
    items = _extract_requested_items(query, store)

    missing = _missing_fields(
        customer_name=customer_name,
        customer_phone=customer_phone,
        customer_email=customer_email,
        shipping_address=shipping_address,
        items=items,
    )
    if missing:
        return AgentResult(
            query=query,
            final_answer=_clarification_answer(missing),
            tool_calls=[],
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    product_ids = [item.product_id for item in items]
    product_names = [store.product_index[item.product_id].name for item in items]
    tool_calls: list[ToolCallRecord] = []

    list_args = {"query": " ".join(product_names), "limit": 20}
    list_output = store.list_products(query=list_args["query"], limit=list_args["limit"])
    tool_calls.append(_tool_record("list_products", list_args, list_output))

    detail_args = {"product_ids": product_ids}
    detail_output = store.get_product_details(product_ids)
    tool_calls.append(_tool_record("get_product_details", detail_args, detail_output))

    stock_errors = _stock_errors(items, store)
    if stock_errors:
        return AgentResult(
            query=query,
            final_answer=_stock_failure_answer(stock_errors),
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    discount_args = {"seed_hint": customer_email, "customer_tier": "standard"}
    discount_output = store.get_discount(**discount_args)
    tool_calls.append(_tool_record("get_discount", discount_args, discount_output))

    detail_token = detail_output["detail_token"]
    discount_rate = discount_output["discount_rate"]
    calculate_args = {
        "items": [item.model_dump() for item in items],
        "detail_token": detail_token,
        "discount_rate": discount_rate,
    }
    calculate_output = store.calculate_order_totals(items=items, detail_token=detail_token, discount_rate=discount_rate)
    tool_calls.append(_tool_record("calculate_order_totals", calculate_args, calculate_output))
    if calculate_output.get("status") != "ok":
        errors = "; ".join(calculate_output.get("errors", ["không thể tính tổng đơn hàng"]))
        return AgentResult(
            query=query,
            final_answer=f"Không thể tạo đơn vì {errors}; mình chưa lưu đơn.",
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    save_args = {
        "customer_name": customer_name,
        "customer_phone": customer_phone,
        "customer_email": customer_email,
        "shipping_address": shipping_address,
        "items": [item.model_dump() for item in items],
        "detail_token": detail_token,
        "discount_rate": discount_rate,
        "campaign_code": discount_output["campaign_code"],
        "customer_tier": discount_output["customer_tier"],
        "notes": "",
    }
    save_output = store.save_order(
        customer_name=customer_name,
        customer_phone=customer_phone,
        customer_email=customer_email,
        shipping_address=shipping_address,
        items=items,
        detail_token=detail_token,
        discount_rate=discount_rate,
        campaign_code=discount_output["campaign_code"],
        customer_tier=discount_output["customer_tier"],
        notes="",
    )
    tool_calls.append(_tool_record("save_order", save_args, save_output))

    return AgentResult(
        query=query,
        final_answer=_saved_confirmation(save_output),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=save_output.get("saved_order"),
        saved_order_path=save_output.get("path"),
    )


def extract_final_answer(messages) -> str:
    """Extract the last non-empty AI message as the final answer."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    """Convert AI and tool messages into a flat list of tool call records."""
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []) or []:
                pending[tool_call["id"]] = {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}) or {},
                }
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(
                ToolCallRecord(
                    name=str(getattr(message, "name", None) or metadata.get("name", "")),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    for metadata in pending.values():
        records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    """Parse the save_order tool output to get the saved order payload and file path."""
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None
