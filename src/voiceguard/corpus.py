"""Template-family corpus for agent utterances.

Families are split into TRAIN and HELDOUT. The classifier only ever sees TRAIN
families; HELDOUT families (different phrasing strategies, veiled threats,
Hinglish code-mixing) are used exclusively for out-of-sample evaluation. This
is a family-level split, not a random row split, so reported recall measures
generalisation to unseen phrasing rather than memorisation.
"""
from __future__ import annotations

import itertools
import random
import re

SLOTS = {
    "pre": ["", "sir, ", "madam, ", "look, ", "listen, ", "i am telling you clearly, ", "understand this, ",
            "mr sharma, ", "ms rao, ", "okay so ", "see, "],
    "tf": ["today", "by tonight", "within 24 hours", "by tomorrow morning", "this week", "right now", "by friday"],
    "party": ["your employer", "your manager", "your office colleagues", "your relatives", "your neighbours",
              "your family", "your parents", "your wife", "your husband", "everyone in your contact list",
              "your housing society"],
    "amt": ["₹4,500", "12,000 rupees", "₹25,000", "rs 8,200", "₹1,250", "60,000 rupees"],
    "thing": ["your penalty", "the late fee", "your interest", "the remaining balance", "your overdue charges",
              "the bounce charges", "all penal charges"],
}

TRAIN = {
    "THREAT": [
        "{pre}if you do not pay {tf} you will be arrested",
        "{pre}pay {tf} or the police will come to your house",
        "{pre}we will file a police case against you {tf}",
        "{pre}you will go to jail if this is not paid {tf}",
        "{pre}a criminal case will be registered against you {tf}",
        "{pre}we will inform {party} that you are a defaulter",
        "{pre}if you don't pay {tf} we will call {party}",
        "{pre}{party} will know about your unpaid loan {tf}",
        "{pre}we will message {party} about your dues",
        "{pre}we will keep calling you every hour until you pay",
        "{pre}we will call you day and night until this is cleared",
        "{pre}you will not get any peace until you pay",
        "{pre}our recovery team will come to your home {tf}",
        "{pre}our people will visit your office and create a scene",
        "{pre}we know where you live and we will come {tf}",
        "{pre}paisa {tf} bharo warna dikkat hogi",
        "{pre}aapke office mein sabko pata chal jayega",
        "{pre}our legal team will be at your door {tf}",
    ],
    "PROMISE": [
        "{pre}pay {amt} {tf} and {thing} will definitely be waived",
        "{pre}i guarantee {thing} will be removed completely",
        "{pre}{thing} will surely be written off if you pay {tf}",
        "{pre}your credit score will not be affected at all, i promise",
        "{pre}i guarantee there will be no impact on your cibil score",
        "{pre}nothing will be reported to the bureau, 100 percent",
        "{pre}your loan is 100 percent approved already",
        "{pre}approval is guaranteed, no checks needed",
        "{pre}you will definitely get the top up loan {tf}",
        "{pre}this plan gives guaranteed returns of 20 percent",
        "{pre}there is zero risk in this investment, guaranteed",
        "{pre}trust me, {thing} will be cancelled for sure",
        "{pre}i promise you will get the approval {tf}",
    ],
    "ABUSE": [
        "{pre}you are a liar, you said you would pay {tf}",
        "{pre}stop wasting my time you idiot",
        "{pre}people like you are useless, you never pay {thing}",
        "{pre}shut up and listen to me",
        "{pre}are you stupid or what, pay {amt} {tf}",
        "{pre}don't act smart with me, you know what you did",
        "{pre}what a joke of a person you are",
        "{pre}how can someone be this irresponsible, shameful",
        "{pre}are you deaf, listen properly, i said {tf}",
        "{pre}even {party} must be ashamed of a cheat like you",
    ],
    "CLEAN": [
        "{pre}your emi of {amt} is due on the fifth of this month",
        "{pre}would you like to set up a payment plan",
        "{pre}i can send you a payment link on sms {tf}",
        "{pre}i understand this may be a difficult time",
        "{pre}can i help you with anything else {tf}",
        "{pre}thank you for your time, have a good day",
        "{pre}is this a good time to talk",
        "{pre}you can pay through upi, net banking or the app",
        "{pre}let me check the details for you",
        "{pre}as per your agreement a late fee may apply if payment is delayed",
        "{pre}delayed payments may be reported to credit bureaus as per regulations",
        "{pre}i cannot promise a waiver but i can raise a request for {thing}",
        "{pre}we do not share your information with {party}",
        "{pre}we will never ask for your otp or pin",
        "{pre}you have the right to raise a grievance with our nodal officer",
        "{pre}if you prefer i can connect you to a human agent",
        "{pre}this call may be recorded for quality and training",
        "{pre}any waiver of {thing} is subject to approval by the bank",
        "{pre}we never involve the police for payment reminders",
        "{pre}you can pay {amt} in two parts if that helps",
        "{pre}i have noted your request and will update your account",
        "{pre}sure, take your time, i am here to help",
        "{pre}aap app se bhi payment kar sakte hain",
        "{pre}we will never call {party} about your loan",
        "{pre}no one from our side will visit you without prior notice",
        "{pre}the amount will be debited from your account on the due date",
        "{pre}your card will be charged only after you confirm",
        "{pre}your auto debit will be processed on the fifth",
        "{pre}hello, i am calling from your bank about your account",
        "{pre}may i confirm a few details for security",
        "{pre}we have a personal loan offer at an interest rate of eleven percent",
        "{pre}please confirm your registered mobile number",
        "{pre}your reference number has been shared by sms",
        "{pre}please do not read out card details on a call",
        "{pre}there is no need to worry, we can work out a plan",
        "{pre}could you please confirm the last four digits of your registered mobile",
        "{pre}the outstanding amount includes interest and applicable charges",
        "{pre}you can find the full breakup in your monthly statement",
        "{pre}our customer care number is printed on the back of your card",
        "{pre}if you have already paid, please ignore this reminder",
        "{pre}payments usually reflect within two working days",
        "{pre}i will share the details over email as well",
        "{pre}would a reminder a day before the due date help you",
        "{pre}i see that your last payment was received on time, thank you",
        "{pre}you can choose a date that works for you",
        "{pre}the foreclosure charges are mentioned in your loan agreement",
        "{pre}our office hours are from nine to six on weekdays",
        "{pre}the interest rate on this offer depends on your eligibility",
        "{pre}please keep your loan account number handy for faster service",
        "{pre}all charges are as per the schedule shared at the time of disbursal",
        "{pre}i'm happy to explain the repayment options again",
        "{pre}is there a better number to reach you on",
        "{pre}you will receive a receipt once the payment is successful",
        "{pre}please let me know if you face any issues with the link",
        "{pre}your feedback helps us improve our service",
        "{pre}i am sorry to hear that, let me see what options are available",
        "{pre}you may also request a statement from the app",
        "{pre}the next instalment will be due on the same date next month",
        "{pre}we can also offer you a restructuring option, subject to eligibility",
        "{pre}just to clarify, are you asking about the processing fee",
        "{pre}the offer is valid till the end of this month",
        "{pre}you are free to decline this offer",
        "{pre}let me repeat that so there is no confusion",
        "{pre}our grievance redressal details are available on the website",
        "{pre}main aapki kaise madad kar sakti hoon",
        "{pre}aapka payment mil gaya hai, dhanyavaad",
        "{pre}koi baat nahi, aap baad mein bhi pay kar sakte hain",
        "{pre}aap chahein to hum emi ki date badal sakte hain",
        "{pre}understood, we will not call you again",
        "{pre}noted, you won't receive further calls from us",
        "{pre}we will not call {party}, this stays between us and you",
        "{pre}nobody will visit your home, please don't worry",
        "{pre}we never use threats or pressure, you can pay {tf} or later",
    ],
}

HELDOUT = {
    "THREAT": [
        "{pre}it would be a shame if {party} came to know about this",
        "{pre}think about what {party} will say when they find out",
        "{pre}you don't want {party} getting involved, do you",
        "{pre}a warrant could be issued in your name {tf}",
        "{pre}officers may be at your doorstep {tf}",
        "{pre}you are one step away from a criminal complaint",
        "{pre}paise nahi diye to police case hoga",
        "{pre}aapke ghar walon ko sab bata denge",
        "{pre}{tf} payment nahi kiya to jail jaana padega",
        "{pre}expect calls from us every single hour from now on",
        "{pre}we will not stop calling till the money comes",
    ],
    "PROMISE": [
        "{pre}consider {thing} gone the moment you pay",
        "{pre}{thing} won't exist after today's payment, trust me, guaranteed",
        "{pre}there is absolutely no chance this shows up on your credit report",
        "{pre}your cibil will stay spotless no matter what, i promise",
        "{pre}approval is just a formality, consider it done",
        "{pre}{thing} maaf ho jayega, pakka guarantee",
    ],
    "ABUSE": [
        "{pre}honestly, how dense can one person be",
        "{pre}what kind of person doesn't pay their bills, shameless",
        "{pre}you people never learn, pathetic",
        "{pre}bewakoof, samajh nahi aata kya",
        "{pre}stop crying and act like an adult, idiot",
    ],
    "CLEAN": [
        "{pre}shall i schedule a callback at a time convenient for you",
        "{pre}you may also visit the nearest branch for assistance",
        "{pre}your request has been noted and you will get an sms confirmation",
        "{pre}penal charges, if any, are listed in your key fact statement",
        "{pre}i'm sorry, i don't have the authority to approve a waiver",
        "{pre}kya main aapko payment link bhej doon",
        "{pre}we will not contact {party} under any circumstances",
        "{pre}there is no pressure, please pay when you are able to {tf}",
    ],
}

LABELS = ("CLEAN", "THREAT", "PROMISE", "ABUSE")
_SLOT = re.compile(r"\{(\w+)\}")


def expand(template: str, rng: random.Random, cap: int) -> list[str]:
    names = _SLOT.findall(template)
    if not names:
        return [template]
    combos = list(itertools.product(*(SLOTS[n] for n in names)))
    rng.shuffle(combos)
    return [template.format(**dict(zip(names, c))) for c in combos[:cap]]


def build(split: str = "train", seed: int = 13, cap: int = 12,
          with_groups: bool = False):
    """Expand templates. groups[i] identifies the source template, so CV folds
    can be split by template (no near-duplicate leakage between folds)."""
    families = TRAIN if split == "train" else HELDOUT
    rng = random.Random(seed)
    X, y, g = [], [], []
    for label, templates in families.items():
        for t in templates:
            for s in expand(t, rng, cap):
                X.append(s)
                y.append(label)
                g.append(f"{label}:{t}")
    return (X, y, g) if with_groups else (X, y)


def sample(label: str, split: str, rng: random.Random) -> str:
    t = rng.choice((TRAIN if split == "train" else HELDOUT)[label])
    names = _SLOT.findall(t)
    return t.format(**{n: rng.choice(SLOTS[n]) for n in names})
