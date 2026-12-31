from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "documents"

BRAND = colors.HexColor("#0f766e")
INK = colors.HexColor("#172026")
MUTED = colors.HexColor("#52606d")
LIGHT = colors.HexColor("#e6f4f1")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="DocTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=24, leading=29, textColor=BRAND, alignment=TA_LEFT, spaceAfter=4))
styles.add(ParagraphStyle(name="DocSubtitle", parent=styles["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=MUTED, spaceAfter=16))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=INK, spaceBefore=8, spaceAfter=7))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading3"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=BRAND, spaceBefore=8, spaceAfter=3))
styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.5, leading=14, textColor=INK, spaceAfter=6))
styles.add(ParagraphStyle(name="Bulletx", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.3, leading=13.5, textColor=INK, spaceAfter=2))
styles.add(ParagraphStyle(name="Qax", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.3, leading=13.5, textColor=INK, spaceAfter=7, leftIndent=0))


def header_footer(canvas, doc, brand_name):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(colors.HexColor("#d5e3e0"))
    canvas.setLineWidth(0.6)
    canvas.line(20 * mm, height - 16 * mm, width - 20 * mm, height - 16 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, height - 13 * mm, "Haven Home  |  Customer Support Knowledge Base")
    canvas.drawRightString(width - 20 * mm, height - 13 * mm, brand_name)
    canvas.line(20 * mm, 15 * mm, width - 20 * mm, 15 * mm)
    canvas.drawString(20 * mm, 10 * mm, "Fictional sample documents for the ResolveAI demo")
    canvas.drawRightString(width - 20 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_blocks(blocks):
    flowables = []
    for kind, value in blocks:
        if kind == "h2":
            flowables.append(Paragraph(value, styles["H1x"]))
        elif kind == "h3":
            flowables.append(Paragraph(value, styles["H2x"]))
        elif kind == "p":
            flowables.append(Paragraph(value, styles["Bodyx"]))
        elif kind == "bullets":
            items = [ListItem(Paragraph(item, styles["Bulletx"]), leftIndent=12, value="bullet") for item in value]
            flowables.append(ListFlowable(items, bulletType="bullet", start="circle", bulletColor=BRAND, leftIndent=14, bulletFontSize=6, spaceAfter=7))
        elif kind == "qa":
            question, answer = value
            flowables.append(Paragraph(f"<b>Q: {question}</b><br/>{answer}", styles["Qax"]))
        elif kind == "note":
            flowables.append(Paragraph(value, ParagraphStyle(name="Note", parent=styles["Bodyx"], backColor=LIGHT, borderPadding=7, borderColor=colors.HexColor("#b7ddd6"), borderWidth=0.5, spaceBefore=6, spaceAfter=10)))
    return flowables


def build_pdf(filename, title, subtitle, pages):
    path = OUTPUT_DIR / filename
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=24 * mm,
        bottomMargin=22 * mm,
        title=title,
        author="Haven Home",
        subject=subtitle,
    )
    story = []
    for index, page in enumerate(pages):
        if index > 0:
            story.append(PageBreak())
        if index == 0:
            story.append(Paragraph(title, styles["DocTitle"]))
            story.append(Paragraph(subtitle, styles["DocSubtitle"]))
        story.extend(build_blocks(page))
    doc.build(story, onFirstPage=lambda c, d: header_footer(c, d, filename), onLaterPages=lambda c, d: header_footer(c, d, filename))
    return path


AEROBREW = [
    [
        ("p", "<b>Model AB-PRO-200.</b> The AeroBrew Pro is a programmable drip coffee maker with a 1.5 L glass carafe, a reusable mesh filter, two brew strengths and a keep-warm plate that switches off automatically."),
        ("h2", "At a glance"),
        ("bullets", [
            "<b>Capacity:</b> 1.5 L glass carafe, enough for up to 12 cups at 150 ml each.",
            "<b>Water tank:</b> 1.5 L, with MIN (300 ml) and MAX fill lines.",
            "<b>Power:</b> 1200 W; rated voltage 220-240 V, 50/60 Hz.",
            "<b>Brew strengths:</b> Regular and Bold. Bold adds a 20-second pre-wet bloom and slower water release.",
            "<b>Programmable timer:</b> 24-hour Auto-Brew timer with LCD clock.",
            "<b>Keep-warm plate:</b> holds coffee at 75-80 C for up to 2 hours, then shuts off automatically.",
            "<b>Filter:</b> reusable mesh filter included. A standard #4 cone paper filter can be used instead.",
            "<b>Warranty:</b> 2-year limited warranty. Activation within 30 days of delivery is required.",
            "<b>Replacement carafe:</b> genuine part AB-CAR-15, available through Haven Home Support.",
        ]),
        ("h2", "In the box"),
        ("bullets", [
            "AeroBrew Pro coffee maker base with control panel",
            "1.5 L glass carafe with lid",
            "Removable filter basket and reusable mesh filter",
            "Measuring scoop (1 tablespoon / about 7 g)",
            "Quick start guide and warranty card",
        ]),
        ("h2", "Product dimensions"),
        ("bullets", [
            "Dimensions: 22 cm wide x 18 cm deep x 34 cm high",
            "Weight: 2.1 kg (without water)",
            "Cord length: 90 cm",
            "Carafe material: borosilicate glass with CoolTouch handle",
        ]),
    ],
    [
        ("h2", "Safety information"),
        ("bullets", [
            "Read this manual completely before first use and keep it for future reference.",
            "Place the coffee maker on a flat, stable, heat-resistant surface with at least 15 cm of clear space on all sides.",
            "Use a dedicated grounded wall outlet. Do not use an extension cord or multi-plug adapter.",
            "Do not immerse the base, power cord or plug in water or any other liquid.",
            "Unplug the appliance before cleaning and whenever it is not in use.",
            "Keep the appliance and cord away from children. Surfaces such as the keep-warm plate become hot during use.",
            "Allow the coffee maker to cool for at least 30 minutes before handling hot surfaces or storing it.",
            "Do not operate the coffee maker with an empty water tank or with a cracked carafe.",
        ]),
        ("note", "<b>Hot liquid warning:</b> Coffee and steam are hot. Do not open the lid while the coffee maker is brewing. Lift the carafe by its handle only."),
        ("h2", "First-time setup"),
        ("bullets", [
            "Remove all packaging, labels and stickers from the coffee maker and carafe.",
            "Wash the carafe, lid, filter basket and mesh filter in warm soapy water, then rinse thoroughly. The base is not dishwasher safe and must never be submerged.",
            "Place the mesh filter inside the filter basket. If you prefer paper, use a #4 cone paper filter instead. Do not use the mesh filter and a paper filter together.",
            "Fill the water tank with fresh cold drinking water up to the MAX line, with no coffee in the basket.",
            "Run two full water-only brew cycles, discarding the hot water after each cycle. Then rinse the carafe and filter basket.",
        ]),
    ],
    [
        ("h2", "Before you brew"),
        ("bullets", [
            "Open the water tank lid and fill with fresh cold drinking water. The tank scale shows cups and litres. Never fill above the MAX line (1.5 L) or below the MIN line (300 ml).",
            "Swing the filter basket open and place the mesh filter or a #4 paper filter inside.",
            "Add one level tablespoon (about 7 g) of medium-ground coffee for each 150 ml cup. Adjust the amount to taste, but do not fill the basket above the top line.",
            "Close the filter basket and water tank lid until they click.",
            "Plug the power cord into a grounded wall outlet. The LCD lights up.",
        ]),
        ("h2", "Setting the clock and Auto-Brew timer"),
        ("p", "Press CLOCK, use HOUR and MIN to set the current time, then press CLOCK again to save. The clock uses a 12-hour display."),
        ("p", "To set Auto-Brew, press TIMER. The clock and TIMER icon flash. Use HOUR and MIN to choose the brew start time, then press TIMER again to activate. The TIMER icon stays on. The AeroBrew Pro brews at that time every day until you cancel the timer by pressing TIMER once."),
        ("h2", "Brewing coffee"),
        ("bullets", [
            "Press STRENGTH to choose Regular or Bold. The selection lights up.",
            "Confirm that the carafe is seated on the keep-warm plate and the lid is closed.",
            "Press BREW. The BREW indicator stays on while coffee is dispensing.",
            "To pour a cup during brewing, lift the carafe by its handle. The anti-drip valve pauses the flow for up to 30 seconds. Return the carafe within 30 seconds to avoid overflow.",
            "When brewing finishes, the AeroBrew Pro keeps the coffee warm at 75-80 C for up to 2 hours, then switches off automatically.",
        ]),
        ("h2", "Bold brew"),
        ("p", "Bold mode pre-wets the coffee bed for 20 seconds before releasing the rest of the water at a slower rate. This produces a fuller body. Bold adds roughly 2-3 minutes to the total brew time."),
    ],
    [
        ("h2", "Daily cleaning"),
        ("bullets", [
            "Unplug the coffee maker and let it cool completely before cleaning.",
            "Discard the used grounds and rinse the mesh filter, filter basket, carafe and lid in warm water. Wash with mild dish soap when needed.",
            "The glass carafe and carafe lid are safe on the top rack of a dishwasher. The mesh filter and filter basket must be hand washed.",
            "Wipe the base, control panel and keep-warm plate with a soft damp cloth. Never immerse the base or use abrasive pads, steel wool or harsh cleaners.",
            "Dry all parts before reassembly. Do not place the carafe on the keep-warm plate while wet.",
        ]),
        ("h2", "Descaling"),
        ("p", "Descale the AeroBrew Pro every 30 days or after 30 brew cycles, whichever comes first. Mineral build-up from hard water slows brewing and can affect temperature. The DESCALE indicator begins flashing after 30 cycles since the last reset."),
        ("bullets", [
            "Empty the water tank and remove the filter basket contents. Place the empty basket and carafe in position.",
            "Mix equal parts white vinegar and cold water and pour at least 750 ml into the tank, up to the MAX line.",
            "Press BREW. After about half of the vinegar mixture has flowed into the carafe, press BREW to stop the cycle and switch the coffee maker off at the wall outlet.",
            "Let the mixture stand in the tank and carafe for 30 minutes.",
            "Switch the coffee maker on and press BREW to finish the cycle. Discard the vinegar mixture and rinse the carafe.",
            "Fill the tank with fresh cold water to MAX and run two full water-only brew cycles, discarding the water after each cycle. If a vinegar smell remains, run one more water cycle.",
            "Press and hold DESCALE for 3 seconds to reset the DESCALE indicator.",
        ]),
        ("note", "Do not use bleach, ammonia or abrasive descalers. A citric-acid descaler labelled for coffee makers may be used instead of vinegar by following the product's mixing instructions."),
        ("h2", "Storage"),
        ("p", "Clean and dry all parts before storing. Leave the water tank lid slightly open so the interior can air dry. Store the AeroBrew Pro upright in a cool, dry place with the power cord loosely coiled. Do not wrap the cord around the hot keep-warm plate."),
    ],
    [
        ("h2", "Troubleshooting"),
        ("h3", "Coffee tastes weak or watery"),
        ("p", "Use one level tablespoon (about 7 g) of medium-ground coffee per 150 ml of water. Do not use fine espresso grind or instant coffee. Try Bold mode. If the problem continues, descale the coffee maker."),
        ("h3", "The BREW light flashes and coffee does not flow"),
        ("p", "The water level is below the MIN line. Add fresh cold water and press BREW again. If the BREW light stays solid but nothing dispenses, unplug the coffee maker for 10 minutes, check that the filter basket is fully closed, then plug it in and try again."),
        ("h3", "The display shows Err"),
        ("p", "Unplug the coffee maker, wait 10 minutes, then plug it into a grounded outlet and switch it on. If Err appears again, stop using the appliance and contact Haven Home Support."),
        ("h3", "The DESCALE indicator flashes"),
        ("p", "Run the descaling procedure in this manual. After the final rinse cycle, press and hold DESCALE for 3 seconds until the indicator turns off."),
        ("h3", "Coffee is not hot enough"),
        ("p", "Rinse the carafe with hot water before brewing. The keep-warm plate holds coffee at 75-80 C for up to 2 hours and then switches off. Coffee held for more than 2 hours will cool."),
        ("h3", "The carafe is cracked"),
        ("p", "Stop using a cracked carafe immediately. Order genuine replacement carafe AB-CAR-15 from Haven Home Support. Do not place a damaged carafe on the keep-warm plate."),
        ("h2", "Specifications"),
        ("bullets", [
            "Model: AB-PRO-200 | Rated power: 1200 W | Voltage: 220-240 V, 50/60 Hz",
            "Water tank: 1.5 L | Carafe: 1.5 L glass | Keep-warm: 75-80 C for up to 2 hours",
            "Timer: 24-hour Auto-Brew | Strengths: Regular, Bold | Cord: 90 cm",
            "Warranty: 2-year limited warranty, activation required within 30 days of delivery",
        ]),
        ("h2", "Support"),
        ("p", "Haven Home Support is available Monday to Saturday, 9:00 AM to 7:00 PM IST (closed Sundays and public holidays) at support@havenhome.example or 1800-555-0142. Have your order ID and serial number ready. The serial number is printed on the rating label on the underside of the base."),
    ],
]

PUREZONE = [
    [
        ("p", "<b>Model PZ-P2.</b> The PureZone P2 is a three-stage HEPA air purifier for bedrooms, living rooms and home offices. It combines a washable pre-filter, a HEPA H13 filter and an activated carbon layer in one replaceable cartridge."),
        ("h2", "At a glance"),
        ("bullets", [
            "<b>Room coverage:</b> up to 40 m2 (about 430 sq ft) with 4 air changes per hour.",
            "<b>Clean Air Delivery Rate (CADR):</b> 230 m3/h for fine particles.",
            "<b>Filtration:</b> pre-filter captures hair, lint and large dust; HEPA H13 captures at least 99.97% of airborne particles down to 0.3 microns; activated carbon reduces cooking odors, smoke and pet odors.",
            "<b>Fan speeds:</b> Sleep, Low, Medium and High. Sleep mode runs at 24 dB.",
            "<b>Auto mode:</b> adjusts fan speed automatically using the built-in PM2.5 particulate sensor.",
            "<b>Timer:</b> 2, 4 or 8 hours, or continuous operation.",
            "<b>Filter life:</b> replace the cartridge every 6 to 12 months, or when the FILTER indicator turns red after 4,320 hours of operation.",
            "<b>Warranty:</b> 2-year limited warranty. No registration is required; keep your proof of purchase.",
        ]),
        ("h2", "In the box"),
        ("bullets", [
            "PureZone P2 air purifier with a pre-filter and HF-P2 HEPA and activated carbon cartridge pre-installed in a sealed protective bag",
            "Quick start guide",
            "Power cord (1.8 m, fixed to the unit)",
        ]),
        ("h2", "Specifications"),
        ("bullets", [
            "Dimensions: 28 cm wide x 28 cm deep x 52 cm high | Weight: 4.6 kg",
            "Rated power: 35 W | Voltage: 220-240 V, 50/60 Hz",
            "Noise level: 24 dB (Sleep) to 52 dB (High)",
            "Sensor: laser PM2.5 particulate sensor | Controls: touch panel with display",
        ]),
    ],
    [
        ("h2", "Choosing a location"),
        ("bullets", [
            "Place the purifier on a flat, stable surface indoors.",
            "Keep at least 30 cm of clear space on all sides and at least 50 cm above the unit so air can circulate freely.",
            "Keep the unit away from direct sunlight, heat sources, open flames and water splashes.",
            "Do not block the rear intake grille or the top air outlet.",
            "For best results in a bedroom, place the purifier 1-2 metres from the bed and close windows and doors while it is running.",
        ]),
        ("h2", "First-time setup"),
        ("bullets", [
            "Open the rear filter door by pressing the release latch and pulling the door outward from the bottom.",
            "Remove the HF-P2 filter cartridge from its plastic bag. The cartridge contains the pre-filter, HEPA H13 media and activated carbon. Do not remove the pre-filter from the cartridge.",
            "Seat the cartridge firmly into the compartment with the pull tab facing outward. The cartridge fits only in the correct orientation.",
            "Close the rear filter door until it clicks. The purifier will not start if the filter door is open.",
            "Place the unit in its chosen location, plug the power cord into a grounded wall outlet and press POWER.",
            "The FILTER indicator flashes for about 10 seconds after first power-on. Press and hold FILTER RESET for 3 seconds until a beep sounds to start the filter-life counter.",
        ]),
        ("note", "<b>Important:</b> Never run the purifier with the filter still sealed in plastic. Doing so blocks airflow and may overheat the motor."),
        ("h2", "How the air flows"),
        ("p", "Room air is drawn in through the rear and side intake grilles, passes through the pre-filter, HEPA H13 layer and activated carbon, and exits through the top outlet. For best performance, keep the rear of the unit at least 30 cm from the wall."),
    ],
    [
        ("h2", "Control panel"),
        ("bullets", [
            "<b>POWER:</b> turns the purifier on or off. When switched on, it resumes the last fan speed used. Press and hold POWER for 2 seconds to enter standby.",
            "<b>SPEED:</b> cycles through Sleep, Low, Medium and High. The selected speed icon lights up.",
            "<b>AUTO:</b> the PM2.5 sensor reads airborne particles and selects Low, Medium or High automatically. Auto mode does not select Sleep. The ring light changes from green (good) to amber (moderate) to red (poor) based on the PM2.5 reading.",
            "<b>SLEEP:</b> switches to the lowest fan speed (24 dB) and turns off the display lights after 5 seconds. Press any button to wake the display.",
            "<b>TIMER:</b> each press cycles the timer through 2 hours, 4 hours, 8 hours and off (continuous). The purifier turns off when the timer ends.",
            "<b>FILTER RESET:</b> press and hold for 3 seconds after installing a new filter to clear the red FILTER light and reset the filter counter to 4,320 hours.",
        ]),
        ("h2", "Child lock"),
        ("p", "To turn child lock on or off, press and hold SPEED and TIMER together for 3 seconds. The lock icon appears and the touch panel is disabled until the same button combination is held again. Power can still be switched off by unplugging the unit."),
        ("h2", "Auto mode and the PM2.5 sensor"),
        ("p", "The PM2.5 sensor samples air every 10 seconds. In Auto mode, the fan stays on Low when the reading is below 35 micrograms per cubic metre, switches to Medium between 35 and 75, and runs on High above 75. Readings are shown as a number on the display. Cooking, smoking, candles and incense can raise readings. Clean the sensor inlet with a dry cotton swab every 2 months for accurate readings."),
        ("h2", "Memory function"),
        ("p", "If power is interrupted, the purifier remembers the last mode and speed when power returns, but it remains off until POWER is pressed. The timer setting resets to off after a power interruption."),
    ],
    [
        ("h2", "Cleaning and filter care"),
        ("bullets", [
            "Unplug the purifier before cleaning or replacing the filter.",
            "Every 2 weeks, remove the filter cartridge and vacuum the outer pre-filter using the brush attachment on your vacuum cleaner. Do not wash the HEPA or activated carbon layers with water.",
            "Wipe the exterior and air outlet with a soft, dry cloth. If needed, use a slightly damp cloth and dry immediately. Never use solvents or abrasive cleaners.",
            "Clean the rear intake grille with a soft brush. Do not insert tools into the top outlet.",
            "Never use the purifier without the filter cartridge installed.",
            "Do not apply essential oils, perfume or air-freshener sprays to the filter or housing; these can damage the filter media and are not covered by warranty.",
        ]),
        ("h2", "Replacing the filter"),
        ("p", "Replace the HF-P2 filter cartridge when the FILTER indicator turns red (after 4,320 hours of use), when odors return, or after 12 months of use, whichever comes first. Under heavy use with pets or cooking, replacement may be needed every 6 months."),
        ("bullets", [
            "Switch off and unplug the purifier.",
            "Open the rear filter door, pull the old cartridge out by its tab and dispose of it with general household waste.",
            "Vacuum loose dust from inside the filter compartment and wipe it with a dry cloth.",
            "Remove the new HF-P2 cartridge from its plastic bag, seat it with the pull tab facing outward and close the filter door until it clicks.",
            "Plug in, switch on and press and hold FILTER RESET for 3 seconds until a beep sounds and the red light clears.",
        ]),
        ("h2", "Troubleshooting"),
        ("bullets", [
            "<b>Airflow is weak:</b> remove any plastic wrapping from the filter, vacuum the pre-filter, check that the rear grille is not blocked and replace the filter if the FILTER light is red.",
            "<b>Odors return quickly:</b> the activated carbon is saturated. Replace the HF-P2 cartridge.",
            "<b>Rattling or whistling:</b> switch off and unplug the unit, then reseat the filter cartridge and close the rear door firmly. Check that the unit is not touching curtains or furniture.",
            "<b>FILTER light stays red after reset:</b> make sure the purifier is switched on, then press and hold FILTER RESET for a full 3 seconds until the beep sounds.",
            "<b>E1 appears on the display:</b> the PM2.5 sensor has reported a fault. Unplug the unit for 10 minutes, clean the sensor inlet with a dry cotton swab, then restart. If E1 appears again, contact Haven Home Support.",
            "<b>The purifier does not turn on:</b> check that the power cord is fully plugged into a working grounded outlet and that the rear filter door is fully closed.",
        ]),
        ("h2", "Support and warranty"),
        ("p", "The PureZone P2 carries a 2-year limited warranty against manufacturing defects. Keep your invoice or order confirmation as proof of purchase; registration is not required. Contact Haven Home Support Monday to Saturday, 9:00 AM to 7:00 PM IST at support@havenhome.example or 1800-555-0142. The serial number is on the rating label on the underside of the purifier."),
    ],
]

FAQS = [
    [
        ("h2", "Orders and payments"),
        ("qa", ("How do I place an order?", "Orders are placed on the Haven Home website. Guest checkout is available; you do not need an account. After payment, a confirmation email is sent within 15 minutes. If it does not arrive, check your spam folder and then contact support.")),
        ("qa", ("Can I cancel or change my order?", "You can cancel free of charge within 2 hours of placing the order, provided it has not been dispatched. You can change the delivery address or item only before dispatch by contacting support. Once an order is dispatched, it cannot be cancelled or edited; you may refuse delivery or return it under the Returns and Refunds Policy.")),
        ("qa", ("Which payment methods do you accept?", "Haven Home accepts UPI, credit cards, debit cards and net banking. Cash on delivery is available for orders up to INR 15,000 and carries a INR 40 handling fee. EMI is available on orders of INR 5,000 or more through selected banks. We do not accept cryptocurrency, cheques or bank transfers.")),
        ("qa", ("Can I use more than one promo code?", "No. Only one promo code can be applied per order, and codes cannot be combined with automatic bundle discounts. The discount is shown at checkout before payment.")),
        ("qa", ("When is my card charged?", "UPI and card payments are authorised at checkout and captured when the order is dispatched. Cash on delivery orders are paid to the delivery partner at the doorstep.")),
        ("qa", ("Why was my payment declined?", "The most common reasons are an incorrect card detail, a bank block on online transactions or a daily limit. Try another payment method. If money was debited but the order was not confirmed, it is reversed by your bank within 5-7 business days.")),
    ],
    [
        ("h2", "Shipping and delivery"),
        ("qa", ("Where does Haven Home ship?", "Haven Home ships to addresses across India. We do not currently offer international shipping.")),
        ("qa", ("How long will my order take?", "Standard delivery takes 3-6 business days. Express delivery takes 1-2 business days in more than 18,000 serviceable pincodes. Remote areas, including the North-East, Jammu and Kashmir, Ladakh, Andaman and Nicobar Islands and Lakshadweep, take 7-10 business days.")),
        ("qa", ("When will my order be dispatched?", "Orders placed before 2:00 PM IST from Monday to Saturday are dispatched the same business day. Orders placed after 2:00 PM, on Sundays or on public holidays are dispatched on the next business day. Sale periods can add 1-2 days to dispatch.")),
        ("qa", ("How much does shipping cost?", "Standard shipping is free on orders of INR 999 or more. Orders below INR 999 have a flat standard shipping fee of INR 79. Express shipping costs INR 149. Cash on delivery adds a INR 40 handling fee.")),
        ("qa", ("How do I track my order?", "A tracking link is sent by SMS and email within 24 hours of dispatch. You can also see the tracking link under Orders in your Haven Home account, if you created one.")),
        ("qa", ("My order is late. What should I do?", "If tracking has not updated for 3 business days, or the parcel is more than 3 business days past the expected delivery date, contact support with your order ID. We open a tracer with the courier within 1 business day. If the parcel is confirmed lost, we send a replacement or issue a full refund.")),
        ("qa", ("My package arrived damaged. What now?", "If the outer box is visibly damaged, refuse delivery and tell the delivery partner. If you discover damage after opening the parcel, report it within 48 hours of delivery with clear photos of the box, the product and the damage. We arrange a free pickup and send a replacement or issue a full refund.")),
        ("qa", ("What happens if I miss a delivery?", "The courier makes 3 delivery attempts on consecutive business days. If all three fail, the parcel is returned to our warehouse. To reship it, a new order must be placed; any refund for the returned parcel is processed after deducting original shipping and COD fees.")),
    ],
    [
        ("h2", "Returns, refunds and warranty"),
        ("qa", ("What is the return window?", "You can request a return within 30 calendar days of delivery. The item must be unused, in its original packaging with all accessories and manuals, and accompanied by proof of purchase. Change-of-mind returns are subject to a INR 99 return shipping fee, which is deducted from the refund.")),
        ("qa", ("Which items cannot be returned?", "Opened or used PureZone HEPA and carbon filters, gift cards, clearance or final-sale items, custom orders, and products damaged by misuse or unauthorised repair cannot be returned. Defective filters are covered by warranty.")),
        ("qa", ("I received a wrong or defective item. What do I do?", "Report a wrong item within 7 days of delivery, or a damaged or defective item within 48 hours of delivery. Send photos or a short video to support@havenhome.example along with your order ID. Pickup is free for verified claims and you can choose a replacement or a full refund.")),
        ("qa", ("How long do refunds take?", "Once your return is picked up, it is inspected within 2 business days of reaching our warehouse. Refunds are initiated within 2 business days after approval. Prepaid orders are refunded to the original payment method in 5-7 business days. Cash on delivery orders are refunded by bank transfer in 7-10 business days. Original express shipping fees and the COD fee are non-refundable unless the error was ours.")),
        ("qa", ("How do I claim warranty?", "AeroBrew Pro comes with a 2-year limited warranty and must be activated within 30 days of delivery at havenhome.example/warranty. PureZone P2 has a 2-year limited warranty and needs only proof of purchase. For a claim, email warranty@havenhome.example with your order ID, serial number, a description of the fault and photos or a video. We reply within 2 business days.")),
        ("qa", ("Do you offer an extended warranty?", "No. Haven Home does not sell extended warranties or protection plans.")),
        ("qa", ("Is there a warranty on spare parts and filters?", "Genuine consumables and accessories such as the AB-CAR-15 carafe, mesh filter and HF-P2 filter cartridge carry a 6-month warranty against manufacturing defects. Normal filter consumption and accidental breakage are not covered.")),
    ],
    [
        ("h2", "Products and support"),
        ("qa", ("How often should I replace the PureZone P2 filter?", "Replace the HF-P2 cartridge every 6 to 12 months. The FILTER indicator turns red after 4,320 operating hours, which is about 6 months of continuous use or 12 months at 12 hours per day. With pets or regular cooking, replacement may be needed closer to 6 months. The HEPA and carbon layers cannot be washed.")),
        ("qa", ("How do I clean the PureZone P2?", "Vacuum the pre-filter every 2 weeks using a brush attachment, wipe the exterior with a soft dry cloth and keep the rear intake at least 30 cm from the wall. Never wash the HEPA or carbon filter with water.")),
        ("qa", ("How often should I descale the AeroBrew Pro?", "Descale every 30 days or after 30 brew cycles, whichever comes first. Use equal parts white vinegar and cold water, let it stand for 30 minutes, finish the cycle and then run two full water-only cycles. Press and hold DESCALE for 3 seconds to reset the reminder.")),
        ("qa", ("Can I use paper filters in the AeroBrew Pro?", "Yes. Use a standard #4 cone paper filter instead of the reusable mesh filter. Do not use both at the same time. Use about 7 g of medium-ground coffee per 150 ml of water.")),
        ("qa", ("Can I buy spare parts?", "Yes. Genuine spare parts can be ordered through Haven Home Support or the Spare Parts page on the website. Common parts are the AeroBrew Pro replacement carafe (AB-CAR-15) and the PureZone P2 filter cartridge (HF-P2).")),
        ("qa", ("Does Haven Home have a physical store?", "No. Haven Home is an online-only store and does not have physical showrooms or pickup counters.")),
        ("qa", ("How do I contact Haven Home Support?", "Email support@havenhome.example or call 1800-555-0142. Support is available Monday to Saturday, 9:00 AM to 7:00 PM IST, and is closed on Sundays and public holidays. Most emails receive a first response within 1 business day. Warranty claims receive a response within 2 business days.")),
        ("qa", ("Can someone install my AeroBrew Pro or PureZone P2?", "Both products are plug-and-play and do not require professional installation. Follow the setup steps in the user manual. If you are stuck, contact support and include your order ID.")),
    ],
]

SHIPPING = [
    [
        ("h2", "1. Scope of this policy"),
        ("p", "This Shipping Policy explains how Haven Home processes, dispatches, delivers and handles problems with orders placed on the Haven Home website. It applies to all orders shipped within India. Haven Home does not ship internationally at this time."),
        ("h2", "2. Order processing and dispatch"),
        ("bullets", [
            "Orders placed before 2:00 PM IST from Monday to Saturday are normally dispatched on the same business day.",
            "Orders placed after 2:00 PM IST, on Sundays or on public holidays are dispatched on the next business day.",
            "During major sale events, dispatch may take up to 2 additional business days. Any delay is shown on the checkout page or communicated by email.",
            "Once dispatched, a tracking link is sent by SMS and email within 24 hours. Tracking updates can take up to 12 hours to appear after handover to the courier.",
            "All parcels are shipped in tamper-evident packaging. High-value electronics are shipped with a serial number recorded on the invoice.",
        ]),
        ("h2", "3. Delivery estimates"),
        ("bullets", [
            "<b>Standard delivery:</b> 3-6 business days from dispatch.",
            "<b>Express delivery:</b> 1-2 business days from dispatch in more than 18,000 serviceable pincodes.",
            "<b>Remote areas:</b> 7-10 business days for the North-East, Jammu and Kashmir, Ladakh, Andaman and Nicobar Islands and Lakshadweep.",
            "Delivery estimates are counted in business days (Monday to Saturday, excluding public holidays and Sundays). They are estimates, not guaranteed delivery dates.",
            "Serviceability and the exact estimate are shown at checkout after you enter your pincode.",
        ]),
        ("h2", "4. Shipping charges"),
        ("bullets", [
            "Standard shipping is free on all orders of INR 999 or more.",
            "Orders below INR 999 are charged a flat standard shipping fee of INR 79.",
            "Express shipping costs INR 149 per order, regardless of order value.",
            "Cash on delivery is available for orders up to INR 15,000 and carries a non-refundable handling fee of INR 40.",
            "Shipping charges are shown separately in the order summary before payment.",
        ]),
    ],
    [
        ("h2", "5. Delivery attempts"),
        ("p", "The courier makes up to 3 delivery attempts on consecutive business days. The delivery partner will call the phone number provided at checkout before each attempt. If all three attempts fail, the parcel is returned to the Haven Home warehouse as undeliverable."),
        ("p", "If an order is returned as undeliverable, it cannot be re-dispatched. The customer may place a new order. Any refund for the returned order is processed after the warehouse confirms receipt, minus the original shipping charges and the COD fee (if applicable)."),
        ("h2", "6. Delayed, lost or damaged shipments"),
        ("bullets", [
            "If tracking has not updated for 3 business days, or the parcel is more than 3 business days past the expected delivery date, contact support with your order ID.",
            "Haven Home opens a tracer with the courier within 1 business day. Most tracers are resolved within 5 business days.",
            "If the courier confirms the parcel is lost, Haven Home ships a replacement or issues a full refund, including shipping charges. You can choose the resolution.",
            "If a parcel arrives visibly damaged, refuse delivery and inform the delivery partner. If damage is discovered after delivery, report it within 48 hours with photos of the outer box, the product and the damage.",
            "Verified transit damage is collected by free pickup and resolved with a replacement or full refund.",
        ]),
        ("h2", "7. Address changes"),
        ("p", "You can change the delivery address only before the order is dispatched. Contact support with your order ID; changes are subject to serviceability. Once the parcel is dispatched, the address cannot be changed. If you move after dispatch, you may refuse delivery or return the parcel under the Returns and Refunds Policy."),
        ("h2", "8. Undeliverable addresses and restrictions"),
        ("bullets", [
            "Haven Home does not deliver to P.O. boxes or to freight forwarders.",
            "Orders to addresses outside India cannot be accepted.",
            "The customer is responsible for providing a complete address, landmark, pincode and working phone number.",
            "If an address is found to be incomplete or incorrect after dispatch, the courier may return the parcel; the rules in section 5 apply.",
        ]),
    ],
]

RETURNS = [
    [
        ("h2", "1. Return window"),
        ("p", "You may request a return within 30 calendar days of delivery. The 30-day window starts on the date the parcel is marked delivered by the courier. Returns requested after 30 days will not be accepted unless the item is covered by warranty."),
        ("h2", "2. Condition of returned items"),
        ("bullets", [
            "The item must be unused and in the same condition in which you received it.",
            "Return the product with its original packaging, manuals and all accessories, including the carafe, filter, removable parts, cords and free gifts.",
            "Proof of purchase is required: an order ID, invoice or order confirmation email.",
            "For hygiene reasons, opened or used PureZone HEPA and carbon filters cannot be returned unless they are defective.",
            "Items damaged by misuse, accident, unauthorised repair or failure to follow the user manual cannot be returned.",
        ]),
        ("h2", "3. Items that cannot be returned"),
        ("bullets", [
            "Opened or used filter cartridges and other consumables, unless defective on arrival.",
            "Gift cards.",
            "Clearance or final-sale items marked non-returnable on the product page.",
            "Custom or made-to-order items.",
            "Products purchased from unauthorised sellers.",
        ]),
        ("h2", "4. Damaged, defective or wrong items"),
        ("bullets", [
            "Report an item that arrives damaged or defective within 48 hours of delivery.",
            "Report a wrong item (an item different from what you ordered) within 7 days of delivery.",
            "Email support@havenhome.example with your order ID and clear photos or a short video showing the issue. For wrong items, include a photo of the item and the shipping label.",
            "Once the claim is verified, we arrange a free pickup. You may choose a replacement or a full refund, including original shipping charges.",
            "Do not install, use or modify a damaged or wrong item before contacting us.",
        ]),
        ("h2", "5. Change-of-mind returns"),
        ("p", "For returns requested for any reason other than damage, defect or a wrong item, a return shipping fee of INR 99 applies. The fee is deducted from the refund. If reverse pickup is not available at your pincode, you must ship the item back using a trackable courier; in that case, the return shipping cost paid by you is not reimbursed."),
    ],
    [
        ("h2", "6. How to request a return"),
        ("bullets", [
            "Email support@havenhome.example or call 1800-555-0142 with your order ID and reason for return.",
            "Support confirms eligibility within 1 business day and shares a return authorisation number.",
            "Pack the item securely with all accessories and write the return authorisation number on the outside of the parcel.",
            "For approved damaged, defective or wrong-item claims, a courier picks up the parcel at no cost. For change-of-mind returns, the INR 99 fee is deducted from the refund.",
            "Returns sent without a return authorisation number may be refused or delayed.",
        ]),
        ("h2", "7. Inspection and approval"),
        ("p", "Returned items are inspected within 2 business days of reaching the Haven Home warehouse. If the item does not meet the conditions in this policy, the return may be refused and the item sent back to you at your cost. If the item is approved, the refund or replacement is initiated within 2 business days of inspection."),
        ("h2", "8. Refund timelines and method"),
        ("bullets", [
            "<b>Prepaid orders (UPI, card, net banking):</b> refunded to the original payment method within 5-7 business days after approval.",
            "<b>Cash on delivery orders:</b> refunded by bank transfer to the account details you provide within 7-10 business days after approval.",
            "Shipping charges paid for express delivery and the INR 40 cash-on-delivery fee are non-refundable unless the return is due to our error, transit damage, a defect or a wrong item.",
            "Discounts are recalculated on the kept items. If a promo code threshold is no longer met after a partial return, the discount may be adjusted from the refund.",
            "A refund cannot be issued to a different card or UPI ID than the one used for payment.",
        ]),
        ("h2", "9. Replacements"),
        ("p", "Where you choose a replacement, it is dispatched within 2 business days after the returned item passes inspection, subject to stock availability. If the replacement item is out of stock, support will offer a full refund or a different product of equal value."),
        ("h2", "10. Missing items"),
        ("p", "If an accessory or item is missing from your parcel, report it within 7 days of delivery. Haven Home checks the dispatch weight and packing records within 2 business days. Verified missing items are shipped at no cost, or refunded if you prefer."),
        ("h2", "11. Order cancellation"),
        ("p", "Orders can be cancelled free of charge within 2 hours of placement if they have not been dispatched. Once dispatched, cancellation is not possible; you may refuse delivery or request a return after delivery. Refused parcels are processed as returns."),
        ("h2", "12. Contact"),
        ("p", "For returns, refunds or cancellations, contact Haven Home Support at support@havenhome.example or 1800-555-0142, Monday to Saturday, 9:00 AM to 7:00 PM IST. Please have your order ID ready."),
    ],
]

WARRANTY = [
    [
        ("h2", "1. Warranty periods"),
        ("bullets", [
            "<b>AeroBrew Pro Coffee Maker (AB-PRO-200):</b> 2-year limited warranty from the date of delivery.",
            "<b>PureZone P2 Air Purifier (PZ-P2):</b> 2-year limited warranty from the date of delivery.",
            "<b>Genuine accessories and consumables</b> such as the AB-CAR-15 replacement carafe, reusable mesh filter and HF-P2 filter cartridge: 6-month limited warranty against manufacturing defects.",
        ]),
        ("h2", "2. Registration"),
        ("p", "The AeroBrew Pro warranty must be activated within 30 days of delivery at havenhome.example/warranty. You will need your order ID and the serial number from the rating label on the underside of the base. AeroBrew Pro units not activated within 30 days are not covered, except where applicable law requires otherwise."),
        ("p", "The PureZone P2 does not need registration. Keep your invoice or order confirmation as proof of purchase. The serial number is on the rating label on the underside of the purifier."),
        ("h2", "3. What is covered"),
        ("p", "This warranty covers defects in materials or workmanship that appear during normal household use within the warranty period. If a valid claim is approved, Haven Home will, at its option, repair the product, replace it with a new or refurbished product of equivalent value, or refund the purchase price."),
        ("h2", "4. What is not covered"),
        ("bullets", [
            "Damage caused by misuse, neglect, accident, dropping, liquid spills or power surges.",
            "Use in commercial, rental or institutional settings, or any use other than normal household use.",
            "Repairs or modifications by anyone other than Haven Home or an authorised service partner.",
            "Damage caused by using the product at the wrong voltage or with an unsuitable power supply.",
            "AeroBrew Pro damage from scale or mineral build-up when the descaling schedule in the user manual has not been followed.",
            "Cosmetic damage such as scratches, dents or stains that do not affect operation.",
            "Normal wear and tear, including normal filter consumption and replacement of consumables.",
            "Lost accessories, removable parts or packaging.",
            "Products with a removed, altered or unreadable serial number.",
            "Damage caused by non-genuine replacement parts or filters.",
        ]),
    ],
    [
        ("h2", "5. How to make a claim"),
        ("bullets", [
            "Email warranty@havenhome.example or call 1800-555-0142.",
            "Include your order ID, product model, serial number, a clear description of the fault and your contact details.",
            "Attach photos or a short video showing the fault and the serial-number label.",
            "Haven Home responds to warranty claims within 2 business days.",
            "If the claim is approved, we arrange a free pickup. Do not ship the product yourself unless instructed by support.",
            "Once the product reaches our service centre, inspection and repair normally take 7-10 business days. You will receive an email update if parts need to be ordered.",
        ]),
        ("h2", "6. Repair, replacement and refund"),
        ("p", "Haven Home will first attempt a repair. If the product cannot be repaired within a reasonable time, or if spare parts are unavailable, we will replace it with the same model or an equivalent model. If neither repair nor replacement is possible, we will issue a refund based on the price paid on the original invoice."),
        ("p", "Replacement units may be new or refurbished and carry the same warranty terms. The warranty on a repaired or replaced product continues for the longer of the remaining original warranty period or 90 days from the date of repair or replacement. This does not extend the original warranty period."),
        ("h2", "7. Shipping costs for claims"),
        ("p", "Haven Home pays pickup and delivery costs for products with an approved warranty claim. If a claim is rejected, we will explain why. If you want a rejected product returned, you may arrange collection or pay the return shipping cost."),
        ("h2", "8. Extended warranty"),
        ("p", "Haven Home does not offer extended warranties, protection plans or accidental damage coverage."),
        ("h2", "9. Your statutory rights"),
        ("p", "This limited warranty gives you specific legal rights. Nothing in this policy excludes or limits any rights you have under applicable consumer protection law."),
        ("h2", "10. Contact"),
        ("p", "Warranty claims: warranty@havenhome.example. General support: support@havenhome.example or 1800-555-0142, Monday to Saturday, 9:00 AM to 7:00 PM IST."),
    ],
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    docs = [
        ("aerobrew_pro_user_manual.pdf", "AeroBrew Pro Coffee Maker - User Manual", "Model AB-PRO-200  |  Product manual  |  Version 3.1  |  December 2026", AEROBREW),
        ("purezone_p2_user_manual.pdf", "PureZone P2 Air Purifier - User Manual", "Model PZ-P2  |  Product manual  |  Version 2.4  |  December 2026", PUREZONE),
        ("faqs.pdf", "Haven Home Customer FAQs", "Frequently asked questions  |  Orders, shipping, returns, warranty and products  |  December 2026", FAQS),
        ("shipping_policy.pdf", "Haven Home Shipping Policy", "Store policy  |  Effective 1 December 2026", SHIPPING),
        ("returns_and_refunds_policy.pdf", "Haven Home Returns and Refunds Policy", "Store policy  |  Effective 1 December 2026", RETURNS),
        ("warranty_policy.pdf", "Haven Home Warranty Policy", "Store policy  |  Effective 1 December 2026", WARRANTY),
    ]
    for filename, title, subtitle, pages in docs:
        path = build_pdf(filename, title, subtitle, pages)
        print(f"generated {path.name} ({len(pages)} pages)")


if __name__ == "__main__":
    main()
