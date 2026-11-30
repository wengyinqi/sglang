"""CPU-only source-separated PDF assembly and original-page preservation checks.

Validation is usable while required result parts are pending. Final assembly
requires a fully ready spec and visually reviewed source parts. No GPU or model
acceptance is performed by this module.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
from pypdf import PdfReader, PdfWriter


class AssemblyError(ValueError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    path = Path(path)
    data = path.read_bytes()
    return {'path': str(path), 'bytes': len(data), 'sha256': digest(data)}


def checked_identity(expected):
    actual = identity(expected['path'])
    if any(actual[field] != expected[field] for field in ('bytes', 'sha256')):
        raise AssemblyError(f"Changed artifact: {expected['path']}")
    return actual


def content_streams(page):
    contents = page.get('/Contents')
    if contents is None:
        return []
    contents = contents.get_object()
    members = contents if isinstance(contents, list) else [contents]
    return [member.get_object().get_data() for member in members]


def page_snapshot(page, number):
    text = page.extract_text() or ''
    streams = content_streams(page)
    return {
        'page': number,
        'text_utf8_sha256': digest(text.encode('utf-8')),
        'text_characters': len(text),
        'decoded_content_streams': [{'bytes': len(data), 'sha256': digest(data)} for data in streams],
        'mediabox': [str(value) for value in page.mediabox],
        'cropbox': [str(value) for value in page.cropbox],
        'rotation': page.rotation,
    }


def snapshot_pdf(path, include_text=False):
    reader = PdfReader(path)
    result = {'pdf': identity(path), 'pages': [page_snapshot(page, index + 1) for index, page in enumerate(reader.pages)]}
    result['page_count'] = len(result['pages'])
    if include_text:
        result['original_text_by_page'] = [page.extract_text() or '' for page in reader.pages]
    result['scope'] = 'Exact extracted UTF-8 text, decoded page content streams, boxes and rotation; original PDF bytes are independently bound by SHA256. This is not visual rendering verification.'
    return result


def assert_page_preserved(expected, page, number):
    actual = page_snapshot(page, number)
    if actual != expected:
        raise AssemblyError(f'Original page changed: page {number}')


def verify_qa(part):
    checked_identity(part['pdf'])
    checked_identity(part['qa'])
    checked_identity(part['receipt'])
    qa = json.loads(Path(part['qa']['path']).read_text())
    reviewed = qa.get('visual_review', {})
    all_pages = qa.get('all_pages_visually_inspected') is True or (
        reviewed.get('pages_rendered') == part['pages'] and
        reviewed.get('pages_visually_inspected') == list(range(1, part['pages'] + 1)) and
        reviewed.get('remaining_layout_defects') == [])
    if qa.get('status') != 'passed' or not all_pages:
        raise AssemblyError(f"Visual QA incomplete: {part['id']}")
    qa_pdf = qa.get('pdf', qa.get('artifacts', {}).get('pdf'))
    if not qa_pdf or any(qa_pdf.get(field) != part['pdf'][field] for field in ('bytes', 'sha256')):
        raise AssemblyError(f"Visual QA bound to another PDF: {part['id']}")
    receipt = json.loads(Path(part['receipt']['path']).read_text())
    receipt_pdf = receipt.get('pdf', receipt.get('standalone_pdf'))
    if not receipt_pdf or any(receipt_pdf.get(field) != part['pdf'][field] for field in ('bytes', 'sha256')):
        raise AssemblyError(f"Receipt bound to another PDF: {part['id']}")
    source_commit = qa.get('model_source_commit', qa.get('source_marker', {}).get('source_commit'))
    if source_commit != part['model_source_commit']:
        raise AssemblyError(f"Model source mismatch: {part['id']}")
    fingerprint = qa.get('model_source_fingerprint', qa.get('source_fingerprint', {}))
    if fingerprint.get('sha256') != part['model_core_fingerprint']:
        raise AssemblyError(f"Model core fingerprint mismatch: {part['id']}")
    if len(PdfReader(part['pdf']['path']).pages) != part['pages']:
        raise AssemblyError(f"PDF page count changed: {part['id']}")
    return {'id': part['id'], 'pages': part['pages'], 'pdf': part['pdf'], 'qa_status': 'passed', 'model_source_commit': part['model_source_commit']}


def validate_spec(spec):
    if spec.get('kind') != 'source_separated_pending_report_assembly':
        raise AssemblyError('Unsupported assembly spec')
    checked_identity(spec['base']['pdf'])
    checked_identity(spec['base']['preservation'])
    original = json.loads(Path(spec['base']['preservation']['path']).read_text())
    if original['pdf']['sha256'] != spec['base']['pdf']['sha256'] or original['page_count'] != 26:
        raise AssemblyError('Original base identity or page count changed')
    current = snapshot_pdf(spec['base']['pdf']['path'])
    if current['pages'] != original['pages']:
        raise AssemblyError('Original base page text/content changed')
    ready, pending = [], []
    for part in spec['parts']:
        if part['state'] == 'ready':
            ready.append(verify_qa(part))
        else:
            if part.get('pdf') or part.get('model_gate_passed') is True or part.get('performance_result') is True:
                raise AssemblyError(f"Pending part contains completed-result claim: {part['id']}")
            if part.get('required', True):
                pending.append({'id': part['id'], 'state': part['state']})
    if spec['claims'].get('whole_campaign_delivery_complete') is True and pending:
        raise AssemblyError('Incomplete campaign claimed complete')
    if spec['final_assembly_allowed'] and pending:
        raise AssemblyError('Final assembly enabled with required pending parts')
    return {'schema_version': 1, 'kind': 'cpu_report_assembly_spec_validation', 'status': 'pending_required_results' if pending else 'ready', 'base_sha256': current['pdf']['sha256'], 'base_pages_preserved': 26, 'ready_parts': ready, 'pending_parts': pending, 'final_assembly_allowed': spec['final_assembly_allowed'] and not pending, 'whole_campaign_delivery_complete': False, 'gpu_execution': False}


def append_in_memory(paths):
    """Exercise actual pypdf appending without writing any delivery PDF."""
    writer = PdfWriter()
    snapshots, ranges, offset = [], [], 0
    for path in paths:
        snapshot = snapshot_pdf(path)
        snapshots.append(snapshot)
        writer.append(str(path))
        ranges.append({'input': identity(path), 'first_page': offset + 1, 'last_page': offset + snapshot['page_count']})
        offset += snapshot['page_count']
    stream = io.BytesIO()
    writer.write(stream)
    data = stream.getvalue()
    reader = PdfReader(io.BytesIO(data))
    if len(reader.pages) != offset:
        raise AssemblyError('Append lost pages')
    cursor = 0
    for source in snapshots:
        for expected in source['pages']:
            # Keep the local page ordinal for exact snapshot comparison.
            assert_page_preserved(expected, reader.pages[cursor], expected['page'])
            cursor += 1
    return {'status': 'passed', 'page_count': offset, 'parts': ranges, 'in_memory_result_bytes': len(data), 'in_memory_result_sha256': digest(data), 'all_source_page_text_and_decoded_streams_preserved': True, 'delivery_pdf_written': False, 'scope': 'CPU pypdf append mechanics only; no new model data, visual QA of merged output, final report or campaign-complete claim.'}, data


def assemble_final(spec, destination):
    validation = validate_spec(spec)
    if validation['final_assembly_allowed'] is not True:
        raise AssemblyError('Final assembly blocked by pending required parts or disabled specification')
    destination = Path(destination)
    if destination.exists():
        raise AssemblyError('Refusing to overwrite a PDF')
    paths = [spec['base']['pdf']['path']] + [part['pdf']['path'] for part in spec['parts'] if part['state'] == 'ready']
    proof, data = append_in_memory(paths)
    destination.write_bytes(data)
    return {'schema_version': 1, 'kind': 'assembled_report_pending_whole_pdf_visual_qa', 'status': 'generated_pending_merged_visual_qa', 'pdf': identity(destination), 'source_preservation': proof, 'validation': validation, 'whole_campaign_delivery_complete': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--validation-receipt')
    parser.add_argument('--output')
    args = parser.parse_args()
    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text())
    result = assemble_final(spec, args.output) if args.output else validate_spec(spec)
    result['spec'] = identity(spec_path)
    result['helper'] = identity(Path(__file__))
    if args.validation_receipt:
        target = Path(args.validation_receipt)
        if target.exists():
            raise AssemblyError('Refusing to overwrite receipt')
        target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
