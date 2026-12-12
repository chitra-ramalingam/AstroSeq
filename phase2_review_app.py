"""Launch: .venv/Scripts/python.exe -m streamlit run phase2_review_app.py"""
import os
from pathlib import Path
import sqlite3
import uuid

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.Classifiers.K2.Phase2Review import ROOT, CLASSES, LABELS, MODEL_VERSION, POLICY_VERSION, Phase2ReviewService
from src.Classifiers.K2.Phase2ReviewStore import ASSESSMENTS, ReviewStore

st.set_page_config(page_title='AstroSeq Phase 2 research review', layout='wide')
st.title('AstroSeq · Phase 2 research review')
st.warning('Development examples—previously used in evaluation.')
st.caption('Research review only. Retained predictions are model outputs, not verified classifications. Scores are not calibrated probabilities or planet-confirmation confidence.')


@st.cache_resource
def load_development():
    service = Phase2ReviewService()
    hosts, features = service.development()
    return service, hosts, features


@st.cache_data(show_spinner=False)
def load_evidence(epic, _service, _row):
    return _service.evidence(epic, _row)


def chart(points, x, y, title, bins=None):
    fig = go.Figure(go.Scattergl(x=points[x], y=points[y], mode='markers', marker={'size': 3, 'opacity': .4}, name='Existing cadences'))
    if bins is not None:
        fig.add_trace(go.Scatter(x=bins.phase, y=bins['median'], mode='lines', name='Phase-bin median'))
    fig.update_layout(title=title, xaxis_title=x + (' (days)' if x == 'time' else ''), yaxis_title=y,
                      height=380, margin={'t': 45, 'b': 30})
    st.plotly_chart(fig, width='stretch', config={'displayModeBar': True, 'displaylogo': False})


def blank_draft():
    return {'assessment': 'unresolved', 'notes': '', 'references': '',
            'reviewer': st.session_state.get('last_reviewer', ''), 'submission_id': str(uuid.uuid4())}


def current_draft():
    return st.session_state['drafts'][st.session_state['active_epic']]


def remember_draft():
    draft = current_draft()
    for name in ('assessment', 'notes', 'references', 'reviewer'):
        draft[name] = st.session_state.get(name, draft[name])


def has_unsaved_draft():
    draft = current_draft()
    return (draft['assessment'] != 'unresolved' or bool(draft['notes'].strip())
            or bool(draft['references'].strip())
            or bool(draft['reviewer'].strip() and draft['reviewer'] != st.session_state.get('last_reviewer', '')))


def request_host_change():
    target = st.session_state['host']
    current = st.session_state['active_epic']
    if target is None or target == current:
        return
    remember_draft()
    if has_unsaved_draft():
        st.session_state['pending_epic'] = target
        st.session_state['host'] = current
    else:
        if target not in st.session_state['drafts']:
            st.session_state['drafts'][target] = blank_draft()
        st.session_state['active_epic'] = target
        st.session_state['pending_epic'] = None


def reset_draft(epic):
    st.session_state['drafts'][epic] = blank_draft()
    if epic == st.session_state.get('active_epic'):
        st.session_state['loaded_draft_epic'] = None


def go_to(epic):
    if epic not in st.session_state['drafts']:
        st.session_state['drafts'][epic] = blank_draft()
    st.session_state['active_epic'] = epic
    st.session_state['pending_epic'] = None
    st.session_state['loaded_draft_epic'] = None
    st.rerun()


try:
    service, hosts, features = load_development()
    store_path = Path(os.environ.get('ASTROSEQ_REVIEW_DB', str(ROOT / 'outputs/phase2_review/assessments.sqlite3'))).resolve()
    store = ReviewStore(store_path)
except Exception as exc:
    st.error(f'Input/configuration error: {exc}')
    st.stop()

if 'drafts' not in st.session_state:
    st.session_state['drafts'] = {}
if 'active_epic' not in st.session_state:
    st.session_state['active_epic'] = hosts.epic_id.iloc[0]
epic = st.session_state['active_epic']
if epic not in st.session_state['drafts']:
    reset_draft(epic)
# Widget keys are global in Streamlit. Load the selected host's draft before
# creating any of the widgets; fold changes leave these keys untouched.
if st.session_state.get('loaded_draft_epic') != epic:
    for name in ('assessment', 'notes', 'references', 'reviewer'):
        st.session_state[name] = current_draft()[name]
    st.session_state['loaded_draft_epic'] = epic

completed = store.completed(service.run_id)
view = hosts.copy()
view['reviewer_status'] = view.epic_id.map(lambda e: 'Assessment recorded' if e in completed else 'Not yet reviewed')
st.caption('364 development hosts · 83 model outcomes need review · 281 retained model predictions. Human completion is tracked separately; an unresolved assessment also counts as recorded.')
filters = st.columns(4)
query = filters[0].text_input('EPIC search', key='search')
physical = filters[1].selectbox('Predicted class', ['All', *CLASSES], format_func=lambda x: LABELS.get(x, x), key='class_filter')
outcome = filters[2].selectbox('Model review outcome', ['All', 'uncertain_hold', *CLASSES],
                               format_func=lambda x: 'Needs review' if x == 'uncertain_hold' else LABELS.get(x, x), key='policy_filter')
status = filters[3].selectbox('Human review status', ['All', 'Not yet reviewed', 'Assessment recorded'], key='completion_filter')
filter_signature = (query.strip(), physical, outcome, status)
filter_changed = st.session_state.get('filter_signature') != filter_signature
st.session_state['filter_signature'] = filter_signature
if query:
    view = view[view.epic_id.str.contains(query.strip().replace(' ', '_'), case=False, regex=False)]
if physical != 'All':
    view = view[view.predicted_class.eq(physical)]
if outcome != 'All':
    view = view[view.policy_outcome.eq(outcome)]
if status != 'All':
    view = view[view.reviewer_status.eq(status)]

queue = view.epic_id.tolist()
if filter_changed and queue and epic not in queue:
    remember_draft()
    if not has_unsaved_draft():
        go_to(queue[0])
reviewed = sum(item in completed for item in queue)
st.progress(reviewed / len(queue) if queue else 0, text=f'Filtered queue: {reviewed} of {len(queue)} hosts have an assessment')
if epic in queue:
    st.caption(f'Current position: {queue.index(epic) + 1} of {len(queue)}')
elif queue:
    st.caption('The open host is outside the current filter. Select a matching host to enter the filtered queue.')
else:
    st.caption('No hosts match the current filters. The open host remains available below.')
with st.expander(f'Filtered host list ({len(queue)})'):
    st.dataframe(view[['epic_id', 'campaign', 'predicted_class', 'margin', 'policy_outcome', 'reviewer_status']],
                 hide_index=True, width='stretch')

selected_host = epic if epic in queue else None
if st.session_state.get('host') != selected_host:
    st.session_state['host'] = selected_host
st.selectbox('Open host from filtered queue', queue,
             index=queue.index(epic) if epic in queue else None, key='host',
             on_change=request_host_change, placeholder='Select a matching host')
pending = st.session_state.get('pending_epic')
if pending:
    st.warning(f'You have an unsaved assessment for {epic}. Discard that draft before opening {pending}?')
    confirm, stay = st.columns(2)
    if confirm.button('Discard draft & open', key='discard_and_open'):
        reset_draft(epic)
        go_to(pending)
    if stay.button('Keep reviewing this host', key='stay_here'):
        st.session_state['pending_epic'] = None
        st.session_state['loaded_draft_epic'] = None
        st.rerun()

host = hosts.set_index('epic_id').loc[epic]
row = features.loc[epic]
history = store.history(epic, service.run_id)
previous = history[0]['id'] if history else None
st.subheader(epic)
st.write(f'Campaign: {host.campaign if pd.notna(host.campaign) else "Unavailable"}')
c1, c2, c3 = st.columns(3)
c1.metric('Model prediction', LABELS[host.predicted_class])
c2.metric('Top-two score margin', f'{host.margin:.6f}')
c3.metric('Model review outcome', 'Needs review' if host.policy_outcome == 'uncertain_hold' else 'Retained model prediction')
st.caption('These are model outcomes. A retained prediction is not a verified classification.')

plots, review = st.columns([2.2, 1], gap='large')
with plots:
    st.subheader('Existing evidence')
    st.caption('Use each plot’s fullscreen control for closer inspection.')
    with st.spinner('Reading existing local evidence…'):
        evidence = load_evidence(epic, service, row)
    for message in evidence['messages']:
        st.warning(message)
    for i, curve in enumerate(evidence['curves']):
        chart(curve, 'time', 'flux', f'Time-domain light curve · product {i + 1}')
        st.caption(evidence['sources'][i])
    fold_map = {fold['label']: fold for fold in evidence['folds']}
    if fold_map:
        labels = [label for label in ('P/2', 'P', '2P') if label in fold_map]
        selected = st.radio('Saved label-blind fold', labels, horizontal=True, key=f'fold_{epic}')
        fold = fold_map[selected]
        chart(fold['points'], 'phase', 'residual', f'Saved {selected} · {fold["period"]:.8g} days', fold['bins'])
    else:
        st.info('Saved label-blind folds are unavailable for this host.')
    st.caption('Display uses existing quality/cadence and K2SNR normalization helpers. Folds use saved label-blind periods and phase centers; no period search or catalogue-period substitution is performed.')
    with st.expander('Existing diagnostics and missing-data indicators'):
        diagnostic_names = [c for c in service.features if not c.startswith('cnn_embedding_')]
        st.dataframe(pd.DataFrame({'Field': diagnostic_names, 'Saved value': [str(row[c]) for c in diagnostic_names],
                                   'Value missing': [pd.isna(row[c]) for c in diagnostic_names]}), hide_index=True)
        st.write(f'{row[service.features].isna().sum()} / 325 model input values are NaN. Permitted NaNs are preserved, not imputed.')

with review:
    st.subheader('Your assessment')
    st.write('Human review status: ' + ('Assessment recorded' if history else 'Not yet reviewed by you'))
    st.caption('Your proposed assessment is stored separately from the model prediction and its review outcome.')
    st.dataframe(pd.DataFrame({'Physical class': [LABELS[c] for c in CLASSES],
                               'Model score': [host['score__' + c] for c in CLASSES]}), hide_index=True)
    st.info('Margin = largest score − second-largest score. Below 0.40: Needs review. At least 0.40: retain the model prediction. This measures score separation; it does not explain the prediction.')
    st.selectbox('Proposed assessment', ASSESSMENTS, key='assessment', on_change=remember_draft)
    st.text_input('Reviewer identifier', key='reviewer', on_change=remember_draft)
    st.text_area('Notes', key='notes', on_change=remember_draft)
    st.text_area('Evidence references', key='references', on_change=remember_draft,
                 help='Local evidence paths, plot names, or external references you inspected.')
    if has_unsaved_draft():
        st.warning('Unsaved assessment draft. Save it or use Skip for now to discard it before moving to another host.')
    save = st.button('Save assessment', key='save_assessment', width='stretch')
    save_next_col, skip_col = st.columns(2)
    save_next = save_next_col.button('Save & next', key='save_next', width='stretch')
    skip = skip_col.button('Skip for now', key='skip_now', width='stretch')

    if save or save_next:
        remember_draft()
        draft = current_draft()
        try:
            assessment_id = store.append(submission_id=draft['submission_id'], epic=epic,
                                         run_id=service.run_id, model_version=MODEL_VERSION,
                                         model_id=service.model_id, policy_version=POLICY_VERSION,
                                         policy_id=service.policy_id, assessment=draft['assessment'],
                                         notes=draft['notes'], evidence_references=draft['references'],
                                         reviewer=draft['reviewer'], expected_previous=previous)
            st.session_state['last_reviewer'] = draft['reviewer']
            reset_draft(epic)
            st.session_state['saved_message'] = f'Assessment #{assessment_id} saved for {epic}.'
            next_epic = queue[queue.index(epic) + 1] if epic in queue and queue.index(epic) + 1 < len(queue) else None
            if save_next and next_epic:
                go_to(next_epic)
            if save_next and not next_epic:
                st.session_state['saved_message'] += ' End of the filtered queue.'
            st.rerun()
        except (ValueError, OSError, sqlite3.Error) as exc:
            st.error(str(exc))
    if skip:
        reset_draft(epic)
        next_epic = queue[queue.index(epic) + 1] if epic in queue and queue.index(epic) + 1 < len(queue) else None
        st.session_state['saved_message'] = f'Skipped {epic} for now; no assessment was saved.'
        if next_epic:
            go_to(next_epic)
        st.rerun()
    if 'saved_message' in st.session_state:
        st.success(st.session_state.pop('saved_message'))
    st.subheader('Assessment history')
    if history:
        st.write(f'Latest: {history[0]["assessment"]} · {history[0]["reviewer"]} · {history[0]["created_utc"]}')
        st.text('Notes: ' + (history[0]['notes'] or '(none)'))
        st.text('Evidence references: ' + (history[0]['evidence_references'] or '(none)'))
        history_columns = ['created_utc', 'reviewer', 'assessment', 'notes', 'evidence_references',
                           'id', 'previous_id', 'epic', 'run_id', 'model_version', 'model_id',
                           'policy_version', 'policy_id', 'submission_id']
        st.dataframe(pd.DataFrame(history)[history_columns], hide_index=True, width='stretch')
    else:
        st.info('Not yet reviewed by you.')
    with st.expander('Research provenance and local storage'):
        st.json({'model_version': MODEL_VERSION, 'model_sha256': service.model_id,
                 'policy_version': POLICY_VERSION, 'policy_sha256': service.policy_id,
                 'prediction_run': service.run_id, 'assessment_store': str(store_path)})
