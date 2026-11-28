"""WorkshopAuthenticator: first use sets the password, later logins must match."""

import json
import os
import stat

import pytest
from tornado import web

from workshop_hub.auth import PasswordStore, WorkshopAuthenticator, hash_password, verify_password


@pytest.fixture
def auth(tmp_path):
    a = WorkshopAuthenticator(users_file=str(tmp_path / "hub-users.json"))
    a.admin_users = {"00-host"}
    return a


async def login(auth, username, password):
    return await auth.get_authenticated_user(None, {"username": username, "password": password})


async def test_first_login_sets_password_then_must_match(auth, tmp_path):
    user = await login(auth, "07-maria", "pa55word")
    assert user["name"] == "07-maria"
    stored = json.loads((tmp_path / "hub-users.json").read_text())
    assert stored["07-maria"]["hash"].startswith("scrypt$")
    assert "pa55word" not in (tmp_path / "hub-users.json").read_text()
    assert stat.S_IMODE(os.stat(tmp_path / "hub-users.json").st_mode) == 0o600
    again = await login(auth, "07-maria", "pa55word")
    assert again["name"] == "07-maria"


async def test_wrong_password_is_refused(auth):
    await login(auth, "07-maria", "pa55word")
    with pytest.raises(web.HTTPError) as err:
        await login(auth, "07-maria", "other-password")
    assert err.value.status_code == 403
    assert "Wrong password" in err.value.log_message


async def test_username_is_normalized(auth):
    user = await login(auth, "  07-Maria ", "pa55word")
    assert user["name"] == "07-maria"


@pytest.mark.parametrize(
    "bad", ["maria", "7-maria", "007-maria", "07-m", "07-maria_b", "07-1maria", "07-" + "a" * 17, "", "../x"]
)
async def test_bad_username_is_refused_with_a_message(auth, bad, tmp_path):
    with pytest.raises(web.HTTPError) as err:
        await login(auth, bad, "pa55word")
    assert err.value.status_code == 403
    assert "07-maria" in err.value.log_message
    assert not (tmp_path / "hub-users.json").exists()


async def test_short_first_password_is_refused(auth):
    with pytest.raises(web.HTTPError):
        await login(auth, "07-maria", "abc")
    assert (await login(auth, "07-maria", "abcd"))["name"] == "07-maria"


async def test_admin_uses_admin_password_and_is_admin(auth):
    auth.admin_password = "the-admin-token"
    assert await login(auth, "00-host", "guess") is None
    user = await login(auth, "00-host", "the-admin-token")
    assert user["name"] == "00-host" and user["admin"] is True
    # Not stored, so nobody could have claimed the name first.
    assert auth.store.get("00-host") is None


async def test_admin_without_admin_password_uses_first_login(auth):
    auth.admin_users = {"00-host", "01-lead"}
    user = await login(auth, "01-lead", "first-pass")
    assert user["admin"] is True
    normal = await login(auth, "07-maria", "pa55word")
    assert not normal["admin"]
    # Without the admin password nothing protects a table-00 name, so nobody gets it.
    with pytest.raises(web.HTTPError) as err:
        await login(auth, "00-host", "first-pass")
    assert "Table 00 is kept for the organisers" in err.value.log_message


@pytest.mark.parametrize("name", ["00-organiser", "00-dahf3005d03eb", "00-maria", "00-hostx"])
async def test_table_00_names_cannot_be_claimed(auth, tmp_path, name):
    auth.admin_password = "the-admin-token"
    for password in ("pa55word", "the-admin-token"):  # not even with the admin password: not an admin name
        with pytest.raises(web.HTTPError) as err:
            await login(auth, name, password)
        assert err.value.status_code == 403 and "07-maria" in err.value.log_message
    assert not (tmp_path / "hub-users.json").exists()
    # The organiser's own login still works, with the admin password only.
    assert (await login(auth, "00-host", "the-admin-token"))["admin"] is True


async def test_concurrent_first_logins_store_one_password(auth):
    import asyncio

    results = await asyncio.gather(
        login(auth, "03-li", "first-one"), login(auth, "03-li", "second-one"), return_exceptions=True
    )
    ok = [r for r in results if isinstance(r, dict)]
    assert len(ok) == 1  # the other one got "wrong password"


def test_hash_roundtrip_and_reset(tmp_path):
    h = hash_password("secret")
    assert verify_password("secret", h) and not verify_password("Secret", h)
    assert not verify_password("secret", "garbage")
    store = PasswordStore(str(tmp_path / "u.json"))
    assert store.set_if_absent("01-al", h) and not store.set_if_absent("01-al", h)
    assert store.delete("01-al") and store.get("01-al") is None


async def test_enrolment_cap(auth):
    auth.max_users = 2
    auth.admin_password = "the-admin-token"
    await login(auth, "01-al", "pass1")
    await login(auth, "02-bo", "pass2")
    with pytest.raises(web.HTTPError) as err:
        await login(auth, "03-cy", "pass3")
    assert "full" in err.value.log_message
    assert (await login(auth, "01-al", "pass1"))["name"] == "01-al"  # people already enrolled still get in
    assert (await login(auth, "00-host", "the-admin-token"))["admin"]  # admins do not count
